# External baseline integration

The article compares GNN-TrajGAN with DP-TrajGAN, RNC-DP, and LGAN-DP. This repository deliberately does not assign those names to simplified substitute networks.

For each baseline, use one of the following:

1. the original authors' implementation;
2. an implementation audited and approved by the article authors; or
3. preserved generated road-segment sequences from the experiment that produced the article result.

The baseline must use the same processed road graph, test indices, sequence length, privacy budget, and evaluation protocol. Export generated road-segment IDs as a two-dimensional `.pt`, `.npy`, or `.csv` file and run:

```bash
python scripts/evaluate_external_baseline.py \
  --reference-checkpoint outputs/checkpoints/<matching-gnn-run>.pt \
  --synthetic external_baselines/<method-output>.pt \
  --method-name DP-TrajGAN \
  --epsilon 0.5 \
  --seed 42 \
  --protocol paired_conditioned
```

The adapter verifies dimensions, road-segment ID range, processed-dataset checksum, and reference split. It then evaluates every method with the same metric code.

Do not mix coordinate-level and road-segment-level outputs silently. Coordinate outputs must first be map-matched using the same OSM snapshot and HMM configuration, and that conversion must be documented.
