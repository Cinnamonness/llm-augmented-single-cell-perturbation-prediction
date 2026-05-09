from __future__ import annotations

from pathlib import Path

from .config import resolve_path
from .utils import ensure_parent, first_present, load_module, write_json

CELL_LINE_CANDIDATES = ["cell_line", "cell_type", "celltype", "cell_type_coarse"]
PERTURBATION_CANDIDATES = [
    "condition",
    "perturbation",
    "product_name",
    "drug",
    "compound",
    "treatment",
    "cov_drug",
    "cov_drug_name",
    "target",
    "gene",
]
DOSE_CANDIDATES = ["dose", "dose_value", "concentration", "dose_level", "dose_val", "dosage", "cov_dose"]
SAMPLE_CANDIDATES = ["sample", "sample_id", "replicate", "well", "hash_id", "plate_well"]


def download_sciplex3(config: dict) -> Path:
    requests = load_module("requests")
    tqdm_mod = load_module("tqdm")
    destination = resolve_path(config, config["dataset"]["raw_path"])
    ensure_parent(destination)
    url = config["dataset"]["download_url"]

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with destination.open("wb") as handle, tqdm_mod.tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=destination.name,
        ) as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                progress.update(len(chunk))
    return destination


def _standardize_obs_columns(adata, config: dict) -> dict[str, str]:
    available = list(adata.obs.columns)
    dataset_cfg = config["dataset"]

    cell_line_col = dataset_cfg.get("cell_line_col") or first_present(CELL_LINE_CANDIDATES, available)
    perturbation_col = dataset_cfg.get("perturbation_col") or first_present(PERTURBATION_CANDIDATES, available)
    dose_col = dataset_cfg.get("dose_col") or first_present(DOSE_CANDIDATES, available)
    sample_col = dataset_cfg.get("sample_col") or first_present(SAMPLE_CANDIDATES, available)

    if not cell_line_col or not perturbation_col:
        raise ValueError(
            "Could not infer required columns from adata.obs. "
            f"Available columns: {available}. "
            "Set dataset.cell_line_col / dataset.perturbation_col in the config."
        )

    mapping = {
        "_cell_line": cell_line_col,
        "_perturbation": perturbation_col,
    }
    if dose_col:
        mapping["_dose"] = dose_col
    if sample_col:
        mapping["_sample"] = sample_col

    for standard_name, source_name in mapping.items():
        adata.obs[standard_name] = adata.obs[source_name].astype(str)

    if "_dose" not in adata.obs.columns:
        adata.obs["_dose"] = "0"
    if "_sample" not in adata.obs.columns:
        adata.obs["_sample"] = adata.obs["_cell_line"] + "::" + adata.obs["_perturbation"] + "::" + adata.obs["_dose"]

    return mapping


def build_subset(config: dict) -> dict:
    sc = load_module("scanpy")
    pd = load_module("pandas")

    raw_path = resolve_path(config, config["dataset"]["raw_path"])
    subset_path = resolve_path(config, config["dataset"]["subset_path"])
    ensure_parent(subset_path)

    adata = sc.read_h5ad(raw_path)
    mapping = _standardize_obs_columns(adata, config)

    requested_cell_lines = set(config["dataset"]["cell_lines"])
    if requested_cell_lines:
        adata = adata[adata.obs["_cell_line"].isin(requested_cell_lines)].copy()

    control_values = {value.lower() for value in config["dataset"]["control_values"]}
    perturbation_counts = (
        adata.obs.loc[~adata.obs["_perturbation"].str.lower().isin(control_values), "_perturbation"]
        .value_counts()
        .sort_values(ascending=False)
    )

    selected = config["dataset"]["selected_perturbations"]
    if selected:
        perturbations_to_keep = set(selected)
    else:
        perturbations_to_keep = set(perturbation_counts.head(config["dataset"]["top_n_perturbations"]).index.tolist())

    keep_mask = adata.obs["_perturbation"].isin(perturbations_to_keep) | adata.obs["_perturbation"].str.lower().isin(control_values)
    adata = adata[keep_mask].copy()

    group_counts = (
        adata.obs.groupby(["_cell_line", "_perturbation", "_dose"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    keep_groups = group_counts[group_counts["n_cells"] >= config["dataset"]["min_cells_per_group"]]
    keep_index = set(
        keep_groups[["_cell_line", "_perturbation", "_dose"]]
        .astype(str)
        .agg("||".join, axis=1)
        .tolist()
    )
    adata = adata[
        adata.obs[["_cell_line", "_perturbation", "_dose"]].astype(str).agg("||".join, axis=1).isin(keep_index)
    ].copy()

    preprocessing = config["preprocessing"]
    if preprocessing["normalize_total"]:
        sc.pp.normalize_total(adata, target_sum=preprocessing["target_sum"])
    if preprocessing["log1p"]:
        sc.pp.log1p(adata)
    if preprocessing["n_hvg"] and preprocessing["n_hvg"] < adata.n_vars:
        sc.pp.highly_variable_genes(adata, n_top_genes=preprocessing["n_hvg"], subset=True)

    adata.write_h5ad(subset_path)

    metadata_path = resolve_path(config, config["metadata"]["path"])
    ensure_parent(metadata_path)
    unique_perturbations = (
        pd.DataFrame({"perturbation_id": sorted(adata.obs.loc[~adata.obs["_perturbation"].str.lower().isin(control_values), "_perturbation"].unique())})
        .assign(target_genes="", description="", protein_sequence="", notes="")
    )
    if not metadata_path.exists():
        unique_perturbations.to_csv(metadata_path, index=False)

    summary = {
        "raw_path": str(raw_path),
        "subset_path": str(subset_path),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "cell_lines": sorted(adata.obs["_cell_line"].unique().tolist()),
        "perturbations": sorted(unique_perturbations["perturbation_id"].tolist()),
        "detected_columns": mapping,
    }
    write_json(summary, subset_path.with_suffix(".summary.json"))
    return summary


def write_metadata_template(config: dict) -> Path:
    pd = load_module("pandas")
    subset_path = resolve_path(config, config["dataset"]["subset_path"])
    metadata_path = resolve_path(config, config["metadata"]["path"])
    ensure_parent(metadata_path)
    sc = load_module("scanpy")
    adata = sc.read_h5ad(subset_path)

    control_values = {value.lower() for value in config["dataset"]["control_values"]}
    perturbations = sorted(
        value
        for value in adata.obs["_perturbation"].unique().tolist()
        if str(value).lower() not in control_values
    )
    pd.DataFrame(
        {
            "perturbation_id": perturbations,
            "target_genes": "",
            "description": "",
            "protein_sequence": "",
            "notes": "",
        }
    ).to_csv(metadata_path, index=False)
    return metadata_path
