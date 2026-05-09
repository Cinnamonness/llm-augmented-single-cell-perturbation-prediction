from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .dataset import build_subset, download_sciplex3, write_metadata_template
from .embeddings import build_embeddings
from .experiment import run_experiment, run_leave_one_perturbation_out_evaluation, run_repeated_seed_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM-augmented single-cell perturbation benchmark.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [
        ("download", "Download the harmonized sciPlex3 h5ad file."),
        ("subset", "Build a small sciPlex3 subset and preprocess it."),
        ("metadata-template", "Write a perturbation metadata CSV for manual curation."),
        ("run", "Run the benchmark comparison."),
        ("run-lopo", "Run leave-one-perturbation-out evaluation."),
    ]:
        command_parser = subparsers.add_parser(name, help=help_text)
        command_parser.add_argument("--config", default="configs/default.toml", help="Path to the TOML config.")

    repeated_parser = subparsers.add_parser("run-repeated", help="Run repeated-seed perturbation hold-out evaluation.")
    repeated_parser.add_argument("--config", default="configs/default.toml", help="Path to the TOML config.")
    repeated_parser.add_argument("--seeds", nargs="+", type=int, required=True, help="Random seeds to evaluate.")

    embeddings_parser = subparsers.add_parser("embeddings", help="Build perturbation embeddings from curated metadata.")
    embeddings_parser.add_argument("--config", default="configs/default.toml", help="Path to the TOML config.")
    embeddings_parser.add_argument(
        "--mode",
        required=True,
        choices=["genept", "pubmedbert", "biobert", "hf_text", "esm2", "openai"],
        help="Embedding backend to build.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(Path(args.config))

    if args.command == "download":
        path = download_sciplex3(config)
        print(path)
        return
    if args.command == "subset":
        summary = build_subset(config)
        print(summary["subset_path"])
        return
    if args.command == "metadata-template":
        path = write_metadata_template(config)
        print(path)
        return
    if args.command == "embeddings":
        output = build_embeddings(config, args.mode)
        print(output)
        return
    if args.command == "run":
        output = run_experiment(config)
        print(output)
        return
    if args.command == "run-repeated":
        output = run_repeated_seed_evaluation(config, args.seeds)
        print(output)
        return
    if args.command == "run-lopo":
        output = run_leave_one_perturbation_out_evaluation(config)
        print(output)
        return
    parser.error(f"Unsupported command: {args.command}")
