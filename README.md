# Matryoshka Vision Transformers

Dynamic, sliceable MLP blocks for ViTs so you can trade hidden-dimension size for latency and activation memory at inference time without retraining from scratch. This repo wraps torchvision ViTs with a **Dynamic MLP (Matryoshka) layer** plus tooling to reorder neurons by importance and run sliced variants.

## TL;DR results (ImageNet-1k, ViT-B/L/H)
- Slice the MLP to 90% of its width and retain ~76–88% top-1 (e.g., ViT-B-16: 76.5% vs 76.6% full). Accuracy drops sharply past 70–60%, especially for activation-magnitude ordering.
- Gradient-based ordering was most stable; K-FAC helped at light slicing but collapsed at aggressive cuts without re-optimizing.
- Latency/activation wins scale linearly with the slice (e.g., ViT-B-16: ~18% latency and ~8% activation reduction at 90%; ~28% latency and ~31% activation reduction at 60%).

## Repo map
- `models/` — ViT definitions with the Matryoshka MLP (`matryoshka_layer.py`, `vit_b_16.py`, `ViT.py`).
- `utils/` — data loaders, importance scoring (K-FAC/grad/activations), weight reordering, evaluation, and a dummy-data smoke test.
- `batch-files/` — example Slurm jobs for running on ImageNet.
- `assets/` — plots generated during analysis.

## Setup
```bash
conda env create -f vit_env.yml
conda activate vit_env
```
Weights are ignored by git; place pretrained weights in `weights/`, e.g. `weights/vit_b_16_mat.pth` from torchvision ViT-B-16 (ImageNet-1k) mapped via `utils/weight_init.py`.

Data defaults to ImageNet paths under `/scratch-nvme/...`; adjust `DATA_PATH`, `LABEL_PATH`, and `CLASSES_FILE` in `utils/data.py` if yours differ.

Env overrides (optional):
```
export IMAGENET_DATA=/path/to/val
export IMAGENET_LABELS=/path/to/Annotations/CLS-LOC/val
export IMAGENET_CLASSES=/path/to/LOC_synset_mapping.txt
export VIT_WEIGHTS=/path/to/vit_b_16_mat.pth
export KFAC_DAMPING=1e-3
```

## Quick smoke test (no ImageNet needed)
Runs a tiny synthetic batch to verify the pipeline:
```bash
python -m utils.smoke_test --weights weights/vit_b_16_mat.pth
```

## Reordering neurons
Produce a permutation based on importance scores and save reordered weights:
```bash
# Activation-magnitude (default, uses weights/vit_b_16_mat.pth)
python -m utils.weight_reorder --loss-type mag

# K-FAC (second-order) if you have losses/losses_kfac.pth
python -m utils.weight_reorder --loss-type kfac
```
This writes `weights/vit_b_16_reordered_<loss_type>.pth`.

## Evaluate sliced models
Requires ImageNet val data at the configured paths:
```bash
# Evaluate reordered weights at several slice settings
python -m utils.eval --loss-type grad

# Evaluate K-FAC reordered weights
python -m utils.eval --loss-type kfac
```
`m_lists` inside `utils/eval.py` control the per-layer hidden sizes (e.g., 3072, 3000, 1536). Top-1/Top-5 are reported for each slice.

Make targets:
```bash
make reorder   # reorder with activation magnitude
make eval      # evaluate reordered weights
make smoke     # synthetic smoke test (no ImageNet)
```

## Notes / caveats
- Slicing past ~70% MLP width causes significant accuracy loss unless you re-optimize; gradient ordering was the most robust in our runs.
- K-FAC estimates helped light slicing but degraded at heavier cuts without interleaved updates.
- Slurm scripts assume a GPU partition and the above ImageNet paths; tweak resource requests and paths as needed.

## Further reading
The accompanying thesis describes the Dynamic MLP layer, permutation symmetry for reordering, and comparative results across activation, gradient, and K-FAC importance scoring.
