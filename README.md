# LLM-Augmented Single-Cell Perturbation Prediction

Benchmark repository for single-cell perturbation prediction with and without biological priors on a curated `sciPlex3` subset.

The project is centered on one concrete question:

> Does adding biologically informed perturbation representations improve prediction of transcriptomic response compared with purely identity-based perturbation features?

The repository is runnable end-to-end and now includes three levels of evaluation:

- one single held-out perturbation split
- repeated-seed perturbation hold-out evaluation
- leave-one-perturbation-out evaluation across the full curated perturbation panel

## Problem Setup

We compare two regimes:

1. `no_priors`
   Perturbations are represented as one-hot identities.
2. `with_priors`
   Perturbations are represented through external biological embeddings derived from curated target-gene information or curated biomedical descriptions.

Because `sciPlex3` is a chemical perturbation dataset, not a CRISPR gene-perturbation dataset, the project uses a biologically meaningful mapping:

`compound -> target gene(s) -> biological embedding`

That makes the comparison coherent:

- `no_priors` tests whether compound identity alone is enough
- `with_priors` tests whether target-level biology transfers to unseen perturbations

## What Is Implemented

### Data pipeline

The repository includes code to:

- load an AnnData `.h5ad` file
- detect relevant `obs` columns for cell line, perturbation, dose, and sample id
- filter to selected perturbations and cell lines
- keep only sufficiently populated `(cell line, perturbation, dose)` groups
- optionally normalize and log-transform
- select HVGs
- save a processed subset with a JSON summary

Implemented in:

- `src/scpert_llm/dataset.py`
- `src/scpert_llm/config.py`

### Baseline models

Three baseline predictors are implemented:

- `PCA + Ridge`
  The target expression delta is compressed with PCA, predicted in latent space with Ridge regression, then reconstructed.
- `MLP`
  A feed-forward network predicts the full perturbation delta directly.
- `Autoencoder + latent regressor`
  An autoencoder learns a latent representation of expression deltas, then a regressor predicts that latent representation from perturbation features.

Implemented in:

- `src/scpert_llm/models.py`

### Biological priors

The code supports several prior families:

- `genept`
  Average of target-gene embeddings from an external gene embedding dictionary.
- `pubmedbert` / `biobert` / `hf_text`
  Mean pooled transformer embeddings over curated perturbation descriptions.
- `esm2`
  Protein-sequence embeddings for curated targets.
- `openai`
  Embeddings over curated target descriptions.

Implemented in:

- `src/scpert_llm/embeddings.py`

### Experiment runner

The experiment runner:

- aggregates cells into perturbation-dose groups
- builds control profiles per cell line
- predicts expression deltas relative to those controls
- performs hold-out perturbation evaluation
- computes `MSE`, `MAE`, and mean per-sample cosine similarity
- saves metrics and sample splits

The evaluation code now also supports:

- repeated-seed hold-out evaluation
- leave-one-perturbation-out evaluation

Implemented in:

- `src/scpert_llm/experiment.py`

## Important Implementation Details

### Aggregation target

The benchmark is run on aggregated group-level responses rather than single cells.

Each sample corresponds to a `(cell line, perturbation, dose, sample)` group, and the model predicts the mean expression delta relative to the average control profile of the same cell line.

### Honest unseen-perturbation split

The `no_priors` implementation was explicitly hardened against leakage.

`OneHotEncoder` for perturbation identity is fit only on the training perturbations. Unseen perturbations in validation and test therefore map to all-zero perturbation vectors, which makes the comparison against biological priors fair.

### Shared feature block

All models receive the same non-perturbation context features:

- one-hot cell line
- log-transformed dose
- cell-line-specific control profile

The only thing that changes between `no_priors` and `with_priors` is the perturbation representation.

## Dataset Used For The Current Results

Two dataset paths exist in the repository:

1. `configs/default.toml`
   Points to the large harmonized `SrivatsanTrapnell2020_sciplex3.h5ad` file from scPerturb.
2. `configs/sciplex3_context.toml`
   Points to a smaller curated `sciplex3.h5ad` subset used for the completed benchmark runs.

The reported results in this README come from the second option.

### Curated benchmark dataset

File used:

- `data/raw/sciplex3.h5ad`

Source:

- Zenodo record `14607156`
- DOI `10.5281/zenodo.14607156`

Observed schema of the downloaded AnnData:

- shape: `26,046 cells x 5,000 genes`
- relevant `obs` columns: `cell_line`, `perturbation1`, `dose_value`, `replicate`, `target`, `pathway_level_1`, `pathway_level_2`

### Processed benchmark subset

Config used:

- `configs/sciplex3_context.toml`

Subset settings:

- cell lines: `A549`, `K562`, `MCF7`
- perturbations: `Alvespimycin`, `Belinostat`, `Dacinostat`, `Flavopiridol`, `Givinostat`, `Hesperadin`, `Quisinostat`, `TAK901`, `Tanespimycin`
- minimum cells per `(cell line, perturbation, dose)` group: `20`
- HVGs kept: `1,000`
- no additional normalization/log1p during the benchmark subset build

Processed result:

- `26,002 cells`
- `1,000 genes`
- `205 aggregated perturbation-dose samples`

Subset summary file:

- `data/processed/sciplex3_context_subset.summary.json`

## Biological Priors Used In Completed Runs

### Gene target embeddings

The completed `genept` runs use the local file:

- `/home/cinnamonness/state_gene_embeddings.pt`

Properties of this embedding source:

- dictionary-like mapping from gene symbol to embedding vector
- `18,801` genes available
- embedding dimension `1280`

Curated target mapping for the 9 compounds is stored in:

- `data/metadata/sciplex3_context_metadata.csv`

Examples:

- `TAK901 -> AURKA;AURKB`
- `Flavopiridol -> CDK9;CDK1;CDK2;CDK4`
- `Alvespimycin -> HSP90AA1;HSP90AB1`
- `Belinostat / Dacinostat / Givinostat / Quisinostat -> HDAC family targets`

Coverage for this run:

- all `15/15` curated target genes were present in the local embedding file

### PubMedBERT text embeddings

A second biological prior was also successfully run in the stronger aggregate evaluations:

- `with_priors::pubmedbert`

This prior is built from the curated perturbation descriptions in:

- `data/metadata/sciplex3_context_metadata.csv`

The model configured for that pathway is:

- `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`

## Evaluation Protocols

### 1. Single held-out perturbation split

Config:

- random seed: `42`
- split strategy: `perturbation`
- `test_fraction = 0.22`
- `val_fraction = 0.11`

Result:

- train: `168`
- val: `22`
- test: `15`

Held-out perturbations in this specific run:

- validation perturbation: `Alvespimycin`
- test perturbation: `Flavopiridol`

### 2. Repeated-seed perturbation hold-out evaluation

Run count:

- `10` seeds: `0..9`

Coverage of test perturbations across those seeds:

- `Alvespimycin`
- `Belinostat`
- `Dacinostat`
- `Givinostat`
- `Hesperadin`
- `TAK901`
- `Tanespimycin`

This is stronger than a single split, but still not exhaustive over all 9 perturbations.

### 3. Leave-one-perturbation-out evaluation

Run count:

- `9` runs, one for each perturbation in the curated panel

This is the strongest evaluation currently available in the repository because every perturbation is used once as the unseen test perturbation.

## Results

### Single-split sanity check

Metrics saved in:

- `results/runs/sciplex3_context/metrics.json`

| Regime | Model | Cosine Similarity | MAE | MSE |
| --- | --- | ---: | ---: | ---: |
| no_priors | PCA + Ridge | **0.3375** | **0.0796** | **0.0525** |
| no_priors | MLP | 0.3239 | 0.0831 | 0.0539 |
| no_priors | Autoencoder | 0.2964 | 0.0892 | 0.0549 |
| with_priors::genept | PCA + Ridge | 0.3239 | 0.0898 | 0.0615 |
| with_priors::genept | MLP | 0.3238 | 0.0874 | 0.0542 |
| with_priors::genept | Autoencoder | 0.3186 | 0.0875 | 0.0536 |

This split is useful as a first check, but too small to support strong claims by itself.

### Repeated-seed hold-out results

Artifacts:

- `results/runs/sciplex3_context/repeated_seed/per_seed_metrics.csv`
- `results/runs/sciplex3_context/repeated_seed/summary.csv`
- `results/runs/sciplex3_context/repeated_seed/summary.json`

Average performance over `10` random seeds:

| Regime | Model | Cosine Mean ± Std | MAE Mean ± Std | MSE Mean ± Std |
| --- | --- | ---: | ---: | ---: |
| no_priors | PCA + Ridge | 0.4988 ± 0.0644 | **0.0786 ± 0.0037** | 0.0470 ± 0.0057 |
| no_priors | MLP | **0.4992 ± 0.0676** | 0.0808 ± 0.0035 | **0.0470 ± 0.0057** |
| no_priors | Autoencoder | 0.4919 ± 0.0750 | 0.0857 ± 0.0048 | 0.0478 ± 0.0063 |
| with_priors::genept | PCA + Ridge | 0.4713 ± 0.0548 | 0.0800 ± 0.0046 | 0.0497 ± 0.0062 |
| with_priors::genept | MLP | 0.4915 ± 0.0646 | 0.0853 ± 0.0032 | 0.0483 ± 0.0059 |
| with_priors::genept | Autoencoder | 0.4840 ± 0.0768 | 0.0857 ± 0.0057 | 0.0488 ± 0.0067 |
| with_priors::pubmedbert | PCA + Ridge | 0.4751 ± 0.0659 | 0.0806 ± 0.0054 | 0.0494 ± 0.0075 |
| with_priors::pubmedbert | MLP | 0.4883 ± 0.0686 | 0.0840 ± 0.0049 | 0.0486 ± 0.0072 |
| with_priors::pubmedbert | Autoencoder | 0.4790 ± 0.0752 | 0.0870 ± 0.0057 | 0.0497 ± 0.0075 |

Repeated-seed interpretation:

- the strongest average cosine score was `no_priors + MLP`
- the strongest average MAE was `no_priors + PCA + Ridge`
- the strongest average MSE was also in the `no_priors` family
- both biological-prior families remained competitive, but neither beat the best identity-based baselines on average

Best model per seed by cosine similarity:

- `no_priors` won `8/10` seeds
- `with_priors::genept` won `2/10` seeds
- `with_priors::pubmedbert` won `0/10` seeds

So repeated-seed evaluation supports a stable conclusion: on this curated benchmark, biological priors do not dominate on average, although they can win on particular held-out perturbations.

### Leave-one-perturbation-out results

Artifacts:

- `results/runs/sciplex3_context/leave_one_out/per_perturbation_metrics.csv`
- `results/runs/sciplex3_context/leave_one_out/summary.csv`
- `results/runs/sciplex3_context/leave_one_out/summary.json`

Average performance over all `9` held-out perturbations:

| Regime | Model | Cosine Mean ± Std | MAE Mean ± Std | MSE Mean ± Std |
| --- | --- | ---: | ---: | ---: |
| no_priors | PCA + Ridge | **0.4756 ± 0.0851** | **0.0783 ± 0.0032** | **0.0472 ± 0.0054** |
| no_priors | MLP | 0.4634 ± 0.0838 | 0.0827 ± 0.0046 | 0.0482 ± 0.0058 |
| no_priors | Autoencoder | 0.4584 ± 0.0978 | 0.0854 ± 0.0034 | 0.0486 ± 0.0058 |
| with_priors::genept | PCA + Ridge | 0.4522 ± 0.0751 | 0.0806 ± 0.0057 | 0.0509 ± 0.0072 |
| with_priors::genept | MLP | 0.4560 ± 0.0824 | 0.0867 ± 0.0045 | 0.0490 ± 0.0061 |
| with_priors::genept | Autoencoder | 0.4528 ± 0.0959 | 0.0858 ± 0.0058 | 0.0499 ± 0.0065 |
| with_priors::pubmedbert | PCA + Ridge | 0.4575 ± 0.0747 | 0.0795 ± 0.0046 | 0.0496 ± 0.0065 |
| with_priors::pubmedbert | MLP | 0.4600 ± 0.0894 | 0.0844 ± 0.0048 | 0.0486 ± 0.0057 |
| with_priors::pubmedbert | Autoencoder | 0.4481 ± 0.0664 | 0.0849 ± 0.0051 | 0.0504 ± 0.0068 |

Leave-one-out interpretation:

- `no_priors + PCA + Ridge` is the strongest overall model by mean cosine, MAE, and MSE
- `pubmedbert` is consistently a bit closer to the no-prior baselines than `genept` in leave-one-out average cosine
- biological priors still do not win on average across all 9 held-out perturbations

Best model family per held-out perturbation:

- `no_priors` was best on `5/9` perturbations
- `with_priors::genept` was best on `2/9` perturbations
- `with_priors::pubmedbert` was best on `2/9` perturbations

Concrete wins for priors:

- `genept` was best for held-out `Alvespimycin` and `Dacinostat`
- `pubmedbert` was best for held-out `Flavopiridol` and `Givinostat`

This is the most informative result in the repository right now: biological priors are not globally superior, but they do help on specific unseen perturbations.

## Overall Conclusion

Across stronger aggregate evaluation:

- the best average models are still identity-based baselines
- `PCA + Ridge` is particularly strong and hard to beat on this curated benchmark
- biological priors are useful, but their benefit is perturbation-dependent rather than universal
- `genept` and `pubmedbert` both show targeted wins on specific held-out compounds, which suggests that priors may become more valuable as evaluation gets harder or metadata improves

So the current answer is not "LLM/biology priors always win". It is more nuanced:

> On this curated `sciPlex3` benchmark, biological priors are competitive and occasionally better, but the strongest average performance still comes from simpler identity-based baselines.

## Reproducibility

### Environment

```bash
conda env create -f environment.yml
conda activate scpert-llm
pip install -e .
```

### Download the curated benchmark dataset

```bash
wget -O data/raw/sciplex3.h5ad.gz 'https://zenodo.org/records/14607156/files/sciplex3.h5ad.gz?download=1'
gzip -df data/raw/sciplex3.h5ad.gz
```

### Build the benchmark subset

```bash
scpert-llm subset --config configs/sciplex3_context.toml
```

### Build biological priors

```bash
scpert-llm embeddings --config configs/sciplex3_context.toml --mode genept
scpert-llm embeddings --config configs/sciplex3_context.toml --mode pubmedbert
```

### Run the evaluations

```bash
scpert-llm run --config configs/sciplex3_context.toml
scpert-llm run-repeated --config configs/sciplex3_context.toml --seeds 0 1 2 3 4 5 6 7 8 9
scpert-llm run-lopo --config configs/sciplex3_context.toml
```

## Repository Layout

```text
configs/
  default.toml                    Large scPerturb-style sciPlex3 config
  sciplex3_context.toml           Curated benchmark config used for current results

data/metadata/
  perturbation_metadata.template.csv
  sciplex3_context_metadata.csv   Curated compound -> target mapping used in the runs

src/scpert_llm/
  cli.py                          Command-line entrypoint
  config.py                       Config loading and path resolution
  dataset.py                      Downloading, preprocessing, subset construction
  embeddings.py                   Gene/text/protein/OpenAI prior builders
  experiment.py                   Split logic, repeated evaluation, model scoring
  models.py                       PCA/Ridge, MLP, autoencoder baselines
  utils.py                        Small helper utilities

results/runs/sciplex3_context/
  metrics.json                    Single-split metrics
  samples.csv                     Single-split aggregated sample split
  repeated_seed/
    per_seed_metrics.csv
    per_seed_splits.csv
    summary.csv
    summary.json
  leave_one_out/
    per_perturbation_metrics.csv
    per_perturbation_splits.csv
    summary.csv
    summary.json
```

## Current Limitations

- The benchmark still uses a curated subset, not the full harmonized `2.5 GB` scPerturb release.
- The perturbation panel is only `9` compounds.
- Compound-to-target mapping is curated manually.
- `genept` and `pubmedbert` were evaluated; `ESM2` and `OpenAI` pathways remain implemented but not fully benchmarked here.
- The benchmark is group-level rather than single-cell-level prediction.

## Recommended Next Steps

The most useful next improvements are:

1. Run the same framework on the larger harmonized `SrivatsanTrapnell2020_sciplex3.h5ad` release.
2. Expand the perturbation panel and improve compound-to-target curation quality.
3. Add `ESM2` and `OpenAI` priors to the same repeated-seed and leave-one-out evaluation tables.
4. Add plots of predicted vs true deltas and per-perturbation win/loss charts.
5. Test whether priors become more useful under harder settings such as cross-cell-line or lower-data regimes.

## GitHub

Suggested remote for publication under the `Cinnamonness` profile:

```bash
git remote add origin git@github.com:Cinnamonness/llm-augmented-single-cell-perturbation-prediction.git
```

## Sources

- scPerturb portal: https://projects.sanderlab.org/scperturb/
- scPerturb harmonized dataset record: https://zenodo.org/records/13350497
- Curated `sciplex3` benchmark dataset record: https://zenodo.org/records/14607156
- sci-Plex paper: https://doi.org/10.1126/science.aax6234
- OpenAI embeddings API reference: https://platform.openai.com/docs/api-reference/embeddings
