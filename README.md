# Matryoshka Vision Transformers

Slice the hidden layers of a pretrained ViT-B/16 at inference time. The benchmark compares the checkpoint’s original neuron order with empirical K-FAC ranking under the same neuron budget, from full width down to 30%.

At 90% retained width, global K-FAC matched the full model’s 81.03% top-1 accuracy to two decimal places. At 50% width, it reached 51.55% top-1 versus 16.94% with the original neuron order.

![ImageNet top-1 accuracy from 50% to 100% retained MLP width for original-order and K-FAC ViT-B/16](reports/accuracy_width.png)

[Measured results](reports/results.csv) · [Latency comparison](reports/accuracy_latency.png) · [Calibration manifest](reports/calibration.txt)

## Run the benchmark

Use Python 3.11 and the PyTorch CUDA 12.8 wheel on an NVIDIA GPU. ImageNet can be supplied as an extracted `val/<WNID>/` tree or as the official validation and development-kit archives in the same directory. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/) · [ImageNet downloads](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 pillow==12.2.0 scipy==1.17.1
python -m utils.weight_init
python run_imagenet.py --imagenet-root /path/to/imagenet --device cuda
python benchmark_imagenet.py --run-dir binaries/benchmark --device cuda
```

The commands write the reordered checkpoint, accuracy CSV, individual timing records, and combined results under `binaries/benchmark`. Run `make smoke test` to check the algorithm without ImageNet or pretrained weights. Use the [CPU wheels](https://pytorch.org/get-started/previous-versions/#v2110) for CPU-only checks. `run_imagenet.py --pilot 16 --device cpu` checks the dataset-to-accuracy workflow on a small subset once ImageNet and the checkpoint are available.

## Measurement protocol

- **Accuracy.** Reserve 8,192 fixed ImageNet validation images for FP32 K-FAC calibration. Evaluate all widths on the same 41,808 remaining images using the torchvision checkpoint transforms and FP16 inference. There is one shared full-width point. Each sliced pair retains the same total number of MLP neurons.
- **Latency and memory.** Time FP32, batch-one forwards on an RTX 3090 with inputs already on the GPU. Use 50 warm-up forwards and 400 timed forwards in each mode. The reported peak is PyTorch CUDA allocated memory during a warm forward in an isolated process.
- **Compute.** The CSV reports analytical matrix MACs for the linear layers, patch projection, and attention matrix products. Parameter storage remains fixed since each width uses slices of the same checkpoint.

## Research notes

- [Neuron-reordering demo](notebooks/neuron_reordering.ipynb) verifies full-width equivalence on a tiny MLP.
- [Iterative pruning comparison](notebooks/iterative_pruning.ipynb) explores layer order using a separate fixed 512-image calibration subset.

Install `jupyter` and `matplotlib` to run the notebooks. The [original thesis experiments](https://github.com/LucVermeer/matryoshka-mlp/tree/4ac3d63c1d7b0527aa0f68186f448439caa95f9e) are in Git history.
