from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from .config import resolve_path
from .embeddings import load_cached_embeddings
from .models import AutoencoderDeltaModel, MLPDeltaModel, PCARidgeModel, compute_metrics
from .utils import ensure_dir, write_json


def _dense_matrix(adata, layer_name: str | None = None) -> np.ndarray:
    scipy_sparse = __import__("scipy.sparse", fromlist=["issparse"])
    matrix = adata.layers[layer_name] if layer_name else adata.X
    if scipy_sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _aggregate_groups(obs, expression: np.ndarray, group_cols: list[str]):
    pd = __import__("pandas")
    group_keys = obs[group_cols].astype(str).agg("||".join, axis=1)
    codes, _ = pd.factorize(group_keys)
    sums = np.zeros((int(codes.max()) + 1, expression.shape[1]), dtype=np.float32)
    counts = np.bincount(codes)
    for row_index, code in enumerate(codes):
        sums[code] += expression[row_index]
    means = sums / counts[:, None]
    aggregated = obs.groupby(group_keys, observed=True).first().reset_index(drop=True)
    aggregated["n_cells"] = counts
    return aggregated, means


def _load_subset(config: dict):
    sc = __import__("scanpy")
    subset_path = resolve_path(config, config["dataset"]["subset_path"])
    if not subset_path.exists():
        raise FileNotFoundError(f"Subset not found: {subset_path}. Run `scpert-llm subset --config ...` first.")
    return sc.read_h5ad(subset_path)


def _build_shared_features(aggregated, control_profiles: np.ndarray) -> np.ndarray:
    pd = __import__("pandas")
    sklearn_preprocessing = __import__("sklearn.preprocessing", fromlist=["OneHotEncoder"])

    cell_encoder = sklearn_preprocessing.OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cell_line_features = cell_encoder.fit_transform(aggregated[["_cell_line"]])
    dose_values = pd.to_numeric(aggregated["_dose"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
    dose_features = np.log10(dose_values + 1.0)
    return np.hstack([cell_line_features, dose_features, control_profiles]).astype(np.float32)


def _build_perturbation_features(aggregated, split: np.ndarray, feature_mode: str, embedding_lookup: dict[str, np.ndarray] | None) -> np.ndarray:
    sklearn_preprocessing = __import__("sklearn.preprocessing", fromlist=["OneHotEncoder"])

    if feature_mode == "no_priors":
        encoder = sklearn_preprocessing.OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(aggregated.loc[split == "train", ["_perturbation"]])
        return encoder.transform(aggregated[["_perturbation"]]).astype(np.float32)

    if not embedding_lookup:
        raise ValueError("Embedding lookup is required for with_priors mode.")
    dim = next(iter(embedding_lookup.values())).shape[0]
    perturbation_features = []
    for perturbation in aggregated["_perturbation"].tolist():
        perturbation_features.append(embedding_lookup.get(perturbation, np.zeros(dim, dtype=np.float32)))
    return np.vstack(perturbation_features).astype(np.float32)


def _split_indices(config: dict, aggregated):
    rng = np.random.default_rng(config["experiment"]["random_seed"])
    strategy = config["experiment"]["split_strategy"]
    val_fraction = float(config["experiment"]["val_fraction"])
    test_fraction = float(config["experiment"]["test_fraction"])

    if strategy == "perturbation":
        unique_perts = aggregated["_perturbation"].unique().tolist()
        rng.shuffle(unique_perts)
        n_test = max(1, int(len(unique_perts) * test_fraction))
        n_val = max(1, int(len(unique_perts) * val_fraction))
        test_perts = set(unique_perts[:n_test])
        val_perts = set(unique_perts[n_test : n_test + n_val])
        split = np.array(
            [
                "test"
                if pert in test_perts
                else "val"
                if pert in val_perts
                else "train"
                for pert in aggregated["_perturbation"].tolist()
            ],
            dtype=object,
        )
    else:
        indices = np.arange(len(aggregated))
        rng.shuffle(indices)
        n_test = max(1, int(len(indices) * test_fraction))
        n_val = max(1, int(len(indices) * val_fraction))
        split = np.array(["train"] * len(indices), dtype=object)
        split[indices[:n_test]] = "test"
        split[indices[n_test : n_test + n_val]] = "val"
    return split


def _split_leave_one_perturbation_out(config: dict, aggregated, left_out_perturbation: str) -> np.ndarray:
    rng = np.random.default_rng(config["experiment"]["random_seed"])
    unique_perts = sorted(aggregated["_perturbation"].unique().tolist())
    remaining = [pert for pert in unique_perts if pert != left_out_perturbation]
    rng.shuffle(remaining)
    if not remaining:
        raise ValueError("Leave-one-out split requires at least two perturbations.")
    val_pert = remaining[0]
    return np.array(
        [
            "test"
            if pert == left_out_perturbation
            else "val"
            if pert == val_pert
            else "train"
            for pert in aggregated["_perturbation"].tolist()
        ],
        dtype=object,
    )


def _fit_and_score(config: dict, x: np.ndarray, y: np.ndarray, split: np.ndarray) -> dict[str, dict[str, float]]:
    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    x_train, y_train = x[train_mask], y[train_mask]
    x_val, y_val = x[val_mask], y[val_mask]
    x_test, y_test = x[test_mask], y[test_mask]

    experiment_cfg = config["experiment"]
    results: dict[str, dict[str, float]] = {}

    pca_model = PCARidgeModel(n_components=int(experiment_cfg["pca_components"]))
    pca_model.fit(x_train, y_train)
    results["pca_ridge"] = compute_metrics(y_test, pca_model.predict(x_test))

    mlp_model = MLPDeltaModel(
        hidden_dims=[int(dim) for dim in experiment_cfg["mlp_hidden_dims"]],
        epochs=int(experiment_cfg["epochs"]),
        learning_rate=float(experiment_cfg["learning_rate"]),
        weight_decay=float(experiment_cfg["weight_decay"]),
    )
    mlp_model.fit(x_train, y_train, x_val, y_val)
    results["mlp"] = compute_metrics(y_test, mlp_model.predict(x_test))

    ae_model = AutoencoderDeltaModel(
        encoder_hidden_dims=[int(dim) for dim in experiment_cfg["autoencoder_hidden_dims"]],
        latent_dim=int(experiment_cfg["latent_dim"]),
        epochs=int(experiment_cfg["epochs"]),
        learning_rate=float(experiment_cfg["learning_rate"]),
        weight_decay=float(experiment_cfg["weight_decay"]),
    )
    ae_model.fit(x_train, y_train, x_val, y_val)
    results["autoencoder"] = compute_metrics(y_test, ae_model.predict(x_test))
    return results


def _prepare_benchmark_data(config: dict):
    adata = _load_subset(config)
    expression = _dense_matrix(adata, config["preprocessing"]["layer"] or None)
    aggregated, treated_matrix = _aggregate_groups(adata.obs, expression, ["_cell_line", "_perturbation", "_dose", "_sample"])

    control_values = {value.lower() for value in config["dataset"]["control_values"]}
    control_mask = aggregated["_perturbation"].str.lower().isin(control_values)
    if control_mask.sum() == 0:
        raise ValueError("No controls found in the subset. Adjust dataset.control_values in the config.")

    control_df = aggregated.loc[control_mask, ["_cell_line"]].copy()
    control_matrix = treated_matrix[control_mask.to_numpy()]
    control_lookup: dict[str, np.ndarray] = {}
    for cell_line in sorted(control_df["_cell_line"].unique().tolist()):
        cell_mask = control_df["_cell_line"] == cell_line
        control_lookup[cell_line] = control_matrix[cell_mask.to_numpy()].mean(axis=0).astype(np.float32)

    aggregated = aggregated.loc[~control_mask].reset_index(drop=True)
    treated_matrix = treated_matrix[~control_mask.to_numpy()]
    control_profiles = np.vstack([control_lookup[cell_line] for cell_line in aggregated["_cell_line"].tolist()]).astype(np.float32)
    shared_features = _build_shared_features(aggregated, control_profiles)
    y = (treated_matrix - control_profiles).astype(np.float32)

    cache_dir = resolve_path(config, config["embeddings"]["cache_dir"])
    embedding_lookups: dict[str, dict[str, np.ndarray]] = {}
    available_embedding_files = sorted(cache_dir.glob("*.npz")) if cache_dir.exists() else []
    for embedding_path in available_embedding_files:
        perturbation_ids, matrix = load_cached_embeddings(embedding_path)
        embedding_lookups[f"with_priors::{embedding_path.stem}"] = {
            perturbation_id: matrix[index] for index, perturbation_id in enumerate(perturbation_ids)
        }

    return aggregated, shared_features, y, embedding_lookups


def _evaluate_on_split(config: dict, aggregated, shared_features: np.ndarray, y: np.ndarray, split: np.ndarray, embedding_lookups: dict[str, dict[str, np.ndarray]]):
    pd = __import__("pandas")
    summary: dict[str, Any] = {
        "n_samples": int(len(aggregated)),
        "n_genes": int(y.shape[1]),
        "split_counts": pd.Series(split).value_counts().to_dict(),
        "results": {},
    }

    x_no_priors = np.hstack([shared_features, _build_perturbation_features(aggregated, split, "no_priors", None)])
    summary["results"]["no_priors"] = _fit_and_score(config, x_no_priors, y, split)

    for regime_name, embedding_lookup in embedding_lookups.items():
        x_with_priors = np.hstack([
            shared_features,
            _build_perturbation_features(aggregated, split, "with_priors", embedding_lookup),
        ])
        summary["results"][regime_name] = _fit_and_score(config, x_with_priors, y, split)

    return summary


def run_experiment(config: dict) -> Path:
    pd = __import__("pandas")
    aggregated, shared_features, y, embedding_lookups = _prepare_benchmark_data(config)
    split = _split_indices(config, aggregated)
    summary = _evaluate_on_split(config, aggregated, shared_features, y, split, embedding_lookups)

    output_dir = ensure_dir(resolve_path(config, config["experiment"]["output_dir"]))
    write_json(summary, output_dir / "metrics.json")
    aggregated.assign(split=split).to_csv(output_dir / "samples.csv", index=False)
    return output_dir / "metrics.json"


def _flatten_summary_rows(summary: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for regime_name, regime_results in summary["results"].items():
        for model_name, metrics in regime_results.items():
            row = dict(context)
            row.update(
                {
                    "regime": regime_name,
                    "model": model_name,
                    "cosine_similarity": float(metrics["cosine_similarity"]),
                    "mae": float(metrics["mae"]),
                    "mse": float(metrics["mse"]),
                }
            )
            rows.append(row)
    return rows


def run_repeated_seed_evaluation(config: dict, seeds: list[int]) -> Path:
    pd = __import__("pandas")
    aggregated, shared_features, y, embedding_lookups = _prepare_benchmark_data(config)
    output_dir = ensure_dir(resolve_path(config, config["experiment"]["output_dir"])) / "repeated_seed"
    ensure_dir(output_dir)

    rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for seed in seeds:
        run_config = deepcopy(config)
        run_config["experiment"]["random_seed"] = int(seed)
        split = _split_indices(run_config, aggregated)
        summary = _evaluate_on_split(run_config, aggregated, shared_features, y, split, embedding_lookups)
        test_perts = sorted(aggregated.loc[split == "test", "_perturbation"].unique().tolist())
        val_perts = sorted(aggregated.loc[split == "val", "_perturbation"].unique().tolist())
        rows.extend(
            _flatten_summary_rows(
                summary,
                {
                    "seed": int(seed),
                    "test_perturbations": "|".join(test_perts),
                    "val_perturbations": "|".join(val_perts),
                },
            )
        )
        run_split_df = aggregated[["_perturbation", "_cell_line", "_dose", "n_cells"]].copy()
        run_split_df["seed"] = int(seed)
        run_split_df["split"] = split
        split_rows.append(run_split_df)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    pd.concat(split_rows, ignore_index=True).to_csv(output_dir / "per_seed_splits.csv", index=False)

    summary_df = (
        results_df.groupby(["regime", "model"], as_index=False)
        .agg(
            cosine_similarity_mean=("cosine_similarity", "mean"),
            cosine_similarity_std=("cosine_similarity", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            n_runs=("seed", "count"),
        )
        .fillna(0.0)
    )
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    write_json(
        {
            "seeds": [int(seed) for seed in seeds],
            "n_runs": int(len(seeds)),
            "summary": summary_df.to_dict(orient="records"),
        },
        output_dir / "summary.json",
    )
    return output_dir / "summary.csv"


def run_leave_one_perturbation_out_evaluation(config: dict) -> Path:
    pd = __import__("pandas")
    aggregated, shared_features, y, embedding_lookups = _prepare_benchmark_data(config)
    output_dir = ensure_dir(resolve_path(config, config["experiment"]["output_dir"])) / "leave_one_out"
    ensure_dir(output_dir)

    perturbations = sorted(aggregated["_perturbation"].unique().tolist())
    rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for left_out_perturbation in perturbations:
        split = _split_leave_one_perturbation_out(config, aggregated, left_out_perturbation)
        summary = _evaluate_on_split(config, aggregated, shared_features, y, split, embedding_lookups)
        val_perts = sorted(aggregated.loc[split == "val", "_perturbation"].unique().tolist())
        rows.extend(
            _flatten_summary_rows(
                summary,
                {
                    "left_out_perturbation": left_out_perturbation,
                    "val_perturbations": "|".join(val_perts),
                },
            )
        )
        run_split_df = aggregated[["_perturbation", "_cell_line", "_dose", "n_cells"]].copy()
        run_split_df["left_out_perturbation"] = left_out_perturbation
        run_split_df["split"] = split
        split_rows.append(run_split_df)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "per_perturbation_metrics.csv", index=False)
    pd.concat(split_rows, ignore_index=True).to_csv(output_dir / "per_perturbation_splits.csv", index=False)

    summary_df = (
        results_df.groupby(["regime", "model"], as_index=False)
        .agg(
            cosine_similarity_mean=("cosine_similarity", "mean"),
            cosine_similarity_std=("cosine_similarity", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            n_runs=("left_out_perturbation", "count"),
        )
        .fillna(0.0)
    )
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    write_json(
        {
            "left_out_perturbations": perturbations,
            "n_runs": int(len(perturbations)),
            "summary": summary_df.to_dict(orient="records"),
        },
        output_dir / "summary.json",
    )
    return output_dir / "summary.csv"
