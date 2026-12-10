"""Evaluate original-order and K-FAC ViT-B/16 prefixes on a fixed ImageNet holdout."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import Subset

from utils.data import image_loader, imagenet_split
from utils.kfac import score_kfac
from utils.pruning import equal_widths, global_widths, mlps, reorder_model
from utils.weight_init import DEFAULT_WEIGHTS, load_vit_b_16


RETAINED_PERCENTS = (100, 90, 80, 70, 60, 50, 40, 30)
MANIFEST = Path(__file__).resolve().parent / "reports/calibration.txt"


def configurations(original, reordered, scores):
    capacities = [layer.linear1.out_features for layer in mlps(original)]
    for percent in RETAINED_PERCENTS:
        uniform = equal_widths(capacities, percent)
        yield "original", original, percent, uniform
        if percent < 100:
            yield "kfac_global", reordered, percent, global_widths(scores, sum(uniform))


@torch.inference_mode()
def evaluate(configs, loader, device, dtype):
    counts = torch.zeros((len(configs), 2), dtype=torch.long, device=device)
    samples = 0
    for batch, (images, labels) in enumerate(loader, start=1):
        images = images.to(device=device, dtype=dtype, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        for i, (_, model, _, widths) in enumerate(configs):
            model.update_m_list(widths)
            matches = model(images).topk(5, dim=1).indices.eq(labels)
            counts[i, 0] += matches[:, 0].sum()
            counts[i, 1] += matches.any(dim=1).sum()
        samples += len(labels)
        if batch % 50 == 0:
            print(f"Evaluated {samples:,}/{len(loader.dataset):,} images at all widths", flush=True)
    return samples, counts.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-root", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", type=int, metavar="N", help="Use N images per split for a short functional check")
    args = parser.parse_args()
    if args.workers < 0 or (args.pilot is not None and not 1 <= args.pilot <= 8192):
        parser.error("Workers must be nonnegative and pilot size must be in 1–8,192")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a pilot.")
    if not args.pilot and device.type != "cuda":
        parser.error("The full benchmark uses FP16 on CUDA. Use --pilot N for a CPU check.")

    calibration, holdout = imagenet_split(args.imagenet_root, MANIFEST)
    if args.pilot:
        calibration = Subset(calibration, range(args.pilot))
        holdout = Subset(holdout, range(args.pilot))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out = args.output_dir or Path("binaries/pilot" if args.pilot else "binaries/benchmark")
    out.mkdir(parents=True, exist_ok=True)

    print(f"Calibrating K-FAC in FP32 on {len(calibration):,} images", flush=True)
    original = load_vit_b_16(args.weights, device)
    scores = score_kfac(original, image_loader(calibration, 8, args.workers, device), device)
    reordered = deepcopy(original)
    reorder_model(reordered, scores)

    sample = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(10)).to(device)
    with torch.inference_mode():
        torch.testing.assert_close(original(sample), reordered(sample), rtol=1e-4, atol=1e-4)
    torch.save({name: tensor.cpu() for name, tensor in reordered.state_dict().items()}, out / "reordered_kfac.pth")

    original.to(dtype=dtype)
    reordered.to(dtype=dtype)
    configs = list(configurations(original, reordered, scores))
    print(f"Evaluating {len(configs)} configurations in {dtype} on {len(holdout):,} held-out images", flush=True)
    loader = image_loader(holdout, 96, args.workers, device)
    samples, counts = evaluate(configs, loader, device, dtype)
    with (out / "accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("ordering", "retained_percent", "actual_percent", "widths", "samples", "top1_correct",
                         "top5_correct", "top1_percent", "top5_percent", "accuracy_dtype"))
        for (ordering, _, percent, widths), (top1, top5) in zip(configs, counts):
            writer.writerow((ordering, percent, 100 * sum(widths) / (12 * 3072), " ".join(map(str, widths)), samples,
                             top1, top5, 100 * top1 / samples, 100 * top5 / samples, str(dtype).removeprefix("torch.")))
    print(f"Saved accuracy results to {out / 'accuracy.csv'}", flush=True)


if __name__ == "__main__":
    main()
