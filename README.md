# GNN-TrajGAN

Code accompanying the article **“GNN-TrajGAN: A Graph Neural Network-Enhanced Generative Adversarial Network for Road-Network-Constrained Trajectory Publishing in Mobile Crowdsensing.”**

The repository contains the model, data preprocessing, HMM map matching, road-network graph construction, privacy-preserving training, trajectory generation, evaluation, and ablation experiment scripts. The T-Drive, GeoLife-GPS, and Porto-GPS datasets are not redistributed; download instructions are provided in `DATA_SOURCES.md`.

## Project structure

```text
configs/                 Experiment configurations
scripts/                 Data, training, evaluation, and plotting commands
src/gnn_trajgan/         Main Python implementation
tests/                   Unit tests
data/demo/                Small synthetic dataset for a quick test
external_baselines/      Baseline-output evaluation instructions
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[all,dev]"
```

Windows users may also run:

```powershell
.\setup_windows.bat
```

## Quick test

Train the model on the included synthetic dataset:

```bash
python scripts/train.py --config configs/demo.yaml --variant full
```

The checkpoint path is printed after training. Evaluate it with:

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/<checkpoint-name>.pt
```

Run the unit tests with:

```bash
python -m pytest -q
```

The synthetic dataset is only for checking that the software runs; it is not used for the article results.

## Prepare the public datasets

```bash
python scripts/download_datasets.py --all
```

T-Drive may require manual download from its official provider. See `DATA_SOURCES.md` for the expected folders and source links.

For each dataset, run:

```bash
python scripts/preprocess_dataset.py --config configs/tdrive.yaml
python scripts/download_osm.py --config configs/tdrive.yaml
python scripts/build_segment_dataset.py --config configs/tdrive.yaml
```

Replace `tdrive.yaml` with `geolife.yaml` or `porto.yaml` as required.

## Train and evaluate

Train the complete model:

```bash
python scripts/train.py --config configs/tdrive.yaml --variant full --epsilon 0.5 --seed 42
```

Available variants are:

```text
full
without_gat
without_attention
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/<checkpoint-name>.pt
```

Run the article experiment grid:

```bash
python scripts/run_article_experiments.py \
  --configs configs/tdrive.yaml configs/geolife.yaml configs/porto.yaml \
  --epsilons 0.5 1.0 \
  --variants full without_gat without_attention \
  --repeats \
  --protocol paired_conditioned
```

Aggregate and plot the outputs:

```bash
python scripts/aggregate_results.py \
  --input outputs/results/all_experiments.json \
  --output outputs/results/article_summary.json

python scripts/plot_results.py \
  --input outputs/results/article_summary.json \
  --output-dir outputs/figures
```

## Differential privacy

The included article configurations apply Opacus DP-SGD to discriminator training. The privacy accountant records the target and spent privacy budget in each checkpoint. The adjacency unit is one trajectory.

## External baselines

Outputs from DP-TrajGAN, RNC-DP, and LGAN-DP can be evaluated under the same processed graph and test split with:

```bash
python scripts/evaluate_external_baseline.py --help
```

See `external_baselines/README.md` for the accepted file formats.

## Reproducibility note

The same configuration files, dataset versions, OpenStreetMap region, random seeds, and software versions should be used when comparing results. Small numerical differences can occur because of stochastic training, hardware, and third-party data updates.

## License

The source code is released under the MIT License. The public datasets and OpenStreetMap data remain subject to their original licenses and terms.
