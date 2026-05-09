from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import resolve_path
from .utils import batched, ensure_dir, load_module


def _load_metadata(config: dict):
    pd = load_module("pandas")
    metadata_path = resolve_path(config, config["metadata"]["path"])
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}. Run `scpert-llm metadata-template --config ...` and fill it first."
        )
    return pd.read_csv(metadata_path).fillna("")


def _save_embeddings(config: dict, mode: str, perturbation_ids: list[str], matrix: np.ndarray) -> Path:
    cache_dir = ensure_dir(resolve_path(config, config["embeddings"]["cache_dir"]))
    output_path = cache_dir / f"{mode}.npz"
    np.savez_compressed(output_path, perturbation_ids=np.array(perturbation_ids, dtype=object), embeddings=matrix)
    return output_path


def build_genept_embeddings(config: dict) -> Path:
    metadata = _load_metadata(config)
    gene_embedding_path = config["embeddings"]["gene_embedding_path"]
    if not gene_embedding_path:
        raise ValueError("Set embeddings.gene_embedding_path to a .pt, .npz, or .json file with gene embeddings.")

    source_path = resolve_path(config, gene_embedding_path)
    suffix = source_path.suffix.lower()
    if suffix == ".pt":
        torch = load_module("torch")
        payload = torch.load(source_path, map_location="cpu")
    elif suffix == ".npz":
        payload = dict(np.load(source_path, allow_pickle=True))
    elif suffix == ".json":
        import json

        payload = json.loads(source_path.read_text(encoding="utf-8"))
    else:
        raise ValueError("Unsupported gene embedding format. Use .pt, .npz, or .json.")

    vectors: list[np.ndarray] = []
    perturbation_ids: list[str] = []
    for row in metadata.itertuples(index=False):
        genes = [gene.strip() for gene in str(row.target_genes).split(";") if gene.strip()]
        gene_vectors = []
        for gene in genes:
            vector = payload.get(gene)
            if vector is None:
                continue
            gene_vectors.append(np.asarray(vector, dtype=np.float32))
        if not gene_vectors:
            continue
        perturbation_ids.append(str(row.perturbation_id))
        vectors.append(np.mean(np.vstack(gene_vectors), axis=0))

    if not vectors:
        raise ValueError("No perturbations could be embedded from the provided gene embedding file.")
    return _save_embeddings(config, "genept", perturbation_ids, np.vstack(vectors))


def build_hf_text_embeddings(config: dict, model_name: str, mode: str) -> Path:
    metadata = _load_metadata(config)
    torch = load_module("torch")
    transformers = load_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModel.from_pretrained(model_name)
    model.eval()

    perturbation_ids: list[str] = []
    vectors: list[np.ndarray] = []
    texts = metadata[["perturbation_id", "description"]].values.tolist()

    with torch.no_grad():
        for batch in batched(texts, config["embeddings"]["batch_size"]):
            ids = [str(item[0]) for item in batch if str(item[1]).strip()]
            descs = [str(item[1]) for item in batch if str(item[1]).strip()]
            if not descs:
                continue
            encoded = tokenizer(
                descs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            outputs = model(**encoded)
            last_hidden = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            perturbation_ids.extend(ids)
            vectors.extend(pooled.cpu().numpy().astype(np.float32))

    if not vectors:
        raise ValueError("No non-empty descriptions found in metadata.")
    return _save_embeddings(config, mode, perturbation_ids, np.vstack(vectors))


def build_esm_embeddings(config: dict) -> Path:
    metadata = _load_metadata(config)
    torch = load_module("torch")
    transformers = load_module("transformers")

    model_name = config["embeddings"]["esm_model"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModel.from_pretrained(model_name)
    model.eval()

    perturbation_ids: list[str] = []
    vectors: list[np.ndarray] = []
    rows = metadata[["perturbation_id", "protein_sequence"]].values.tolist()

    with torch.no_grad():
        for batch in batched(rows, config["embeddings"]["batch_size"]):
            ids = [str(item[0]) for item in batch if str(item[1]).strip()]
            sequences = [str(item[1]) for item in batch if str(item[1]).strip()]
            if not sequences:
                continue
            encoded = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")
            outputs = model(**encoded)
            last_hidden = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            perturbation_ids.extend(ids)
            vectors.extend(pooled.cpu().numpy().astype(np.float32))

    if not vectors:
        raise ValueError("No non-empty protein sequences found in metadata.")
    return _save_embeddings(config, "esm2", perturbation_ids, np.vstack(vectors))


def build_openai_embeddings(config: dict) -> Path:
    metadata = _load_metadata(config)
    openai_mod = load_module("openai")
    client = openai_mod.OpenAI()

    perturbation_ids: list[str] = []
    vectors: list[np.ndarray] = []
    rows = [(str(row.perturbation_id), str(row.description)) for row in metadata.itertuples(index=False) if str(row.description).strip()]

    for batch in batched(rows, config["embeddings"]["batch_size"]):
        ids = [item[0] for item in batch]
        texts = [item[1] for item in batch]
        response = client.embeddings.create(
            model=config["embeddings"]["openai_model"],
            input=texts,
            encoding_format="float",
        )
        perturbation_ids.extend(ids)
        vectors.extend(np.asarray(item.embedding, dtype=np.float32) for item in response.data)

    if not vectors:
        raise ValueError("No non-empty descriptions found in metadata.")
    return _save_embeddings(config, "openai", perturbation_ids, np.vstack(vectors))


def build_embeddings(config: dict, mode: str) -> Path:
    normalized_mode = mode.lower()
    if normalized_mode == "genept":
        return build_genept_embeddings(config)
    if normalized_mode in {"pubmedbert", "biobert", "hf_text"}:
        return build_hf_text_embeddings(config, config["embeddings"]["hf_text_model"], normalized_mode)
    if normalized_mode == "esm2":
        return build_esm_embeddings(config)
    if normalized_mode == "openai":
        return build_openai_embeddings(config)
    raise ValueError(f"Unsupported embedding mode: {mode}")


def load_cached_embeddings(path: str | Path) -> tuple[list[str], np.ndarray]:
    payload = np.load(path, allow_pickle=True)
    perturbation_ids = [str(value) for value in payload["perturbation_ids"].tolist()]
    matrix = np.asarray(payload["embeddings"], dtype=np.float32)
    return perturbation_ids, matrix
