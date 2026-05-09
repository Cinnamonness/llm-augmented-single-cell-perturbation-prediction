from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": {
        "raw_path": "data/raw/SrivatsanTrapnell2020_sciplex3.h5ad",
        "subset_path": "data/processed/sciplex3_subset.h5ad",
        "download_url": "https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1",
        "cell_lines": ["A549", "K562", "MCF7"],
        "selected_perturbations": [],
        "top_n_perturbations": 12,
        "min_cells_per_group": 50,
        "cell_line_col": "",
        "perturbation_col": "",
        "dose_col": "",
        "sample_col": "",
        "control_values": ["control", "Control", "vehicle", "Vehicle", "DMSO", "dmso", "untreated", "Untreated"],
    },
    "preprocessing": {
        "normalize_total": True,
        "target_sum": 1e4,
        "log1p": True,
        "n_hvg": 2000,
        "layer": "",
    },
    "metadata": {
        "path": "data/metadata/perturbation_metadata.csv",
        "target_gene_col": "target_genes",
        "description_col": "description",
        "sequence_col": "protein_sequence",
    },
    "embeddings": {
        "cache_dir": "artifacts/embeddings",
        "gene_embedding_path": "",
        "hf_text_model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "esm_model": "facebook/esm2_t6_8M_UR50D",
        "openai_model": "text-embedding-3-small",
        "batch_size": 8,
    },
    "experiment": {
        "output_dir": "results/runs/default",
        "random_seed": 42,
        "split_strategy": "perturbation",
        "test_fraction": 0.2,
        "val_fraction": 0.1,
        "latent_dim": 64,
        "pca_components": 32,
        "mlp_hidden_dims": [256, 128],
        "autoencoder_hidden_dims": [512, 128],
        "epochs": 50,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": 32,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    merged = _deep_merge(DEFAULT_CONFIG, raw)
    merged["_config_path"] = str(config_path.resolve())
    merged["_project_root"] = str(config_path.resolve().parent.parent)
    return merged


def resolve_path(config: dict[str, Any], value: str) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute():
        return raw_path
    return Path(config["_project_root"]) / raw_path
