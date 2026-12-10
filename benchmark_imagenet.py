"""Measure warm, batch-one FP32 inference for the recorded ImageNet width sweep."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

from utils.weight_init import DEFAULT_WEIGHTS, load_vit_b_16


WARMUP = 50
ITERATIONS = 400
MODES = ("eager", "compiled")
METRICS = ("mean_ms", "median_ms", "p95_ms", "images_per_second_batch_1",
           "peak_cuda_allocated_mib", "incremental_forward_peak_mib")


def model_macs(widths):
    tokens, hidden = 197, 768
    patch_projection = 196 * 3 * 16**2 * hidden
    attention = len(widths) * (4 * tokens * hidden**2 + 2 * tokens**2 * hidden)
    mlp = 2 * tokens * hidden * sum(widths)
    return mlp, patch_projection + attention + mlp + hidden * 1000


@torch.inference_mode()
def measure(model, image, mode):
    device = image.device
    forward = torch.compile(model, dynamic=False) if mode == "compiled" else model
    for _ in range(WARMUP):
        forward(image)
    torch.cuda.synchronize(device)

    resident = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    forward(image)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(ITERATIONS)]
    for start, end in events:
        start.record()
        forward(image)
        end.record()
    torch.cuda.synchronize(device)
    times = [start.elapsed_time(end) for start, end in events]
    mean = statistics.mean(times)
    return {"mean_ms": mean, "median_ms": statistics.median(times),
            "p95_ms": statistics.quantiles(times, n=20, method="inclusive")[-1],
            "images_per_second_batch_1": 1000 / mean,
            "peak_cuda_allocated_mib": peak / 2**20,
            "incremental_forward_peak_mib": (peak - resident) / 2**20}


def run_case(mode, checkpoint, device, widths):
    # Each mode and width gets a fresh process, so compiler caches and allocator state from
    # other configurations cannot contribute to its reported peak.
    torch.cuda.set_device(device)
    model = load_vit_b_16(checkpoint, device)
    model.update_m_list(widths)
    torch.manual_seed(10)
    image = torch.randn(1, 3, 224, 224, device=device)
    result = measure(model, image, mode)
    mlp, total = model_macs(widths)
    result.update(mode=mode, device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                  cuda=torch.version.cuda, dtype="float32", batch_size=1, warmup=WARMUP,
                  iterations=ITERATIONS, widths=widths, mlp_macs=mlp, model_macs_excluding_pointwise_ops=total,
                  stored_parameters=sum(parameter.numel() for parameter in model.parameters()))
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("binaries/benchmark"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Original checkpoint used in the accuracy run")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("The timing sweep requires a CUDA device")

    with (args.run_dir / "accuracy.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        parser.error("The accuracy CSV contains no configurations")
    checkpoints = {"original": args.weights, "kfac_global": args.run_dir / "reordered_kfac.pth"}
    summary = []
    script = str(Path(__file__).resolve())
    with (args.run_dir / "performance.jsonl").open("w", encoding="utf-8") as log:
        for row in rows:
            ordering = row["ordering"]
            metrics = {**row}
            for mode in MODES:
                print(f"Benchmarking {ordering}, {row['retained_percent']}% retained, {mode}", flush=True)
                command = [sys.executable, script, "_case", mode, str(checkpoints[ordering]), str(device),
                           *row["widths"].split()]
                case = json.loads(subprocess.check_output(command, text=True))
                log.write(json.dumps({"ordering": ordering, "retained_percent": row["retained_percent"], **case}) + "\n")
                log.flush()
                metrics.update({f"{mode}_{metric}": case[metric] for metric in METRICS})
                metrics.update({key: case[key] for key in ("device", "torch", "cuda", "batch_size", "warmup", "iterations",
                                                          "mlp_macs", "model_macs_excluding_pointwise_ops",
                                                          "stored_parameters")})
                metrics["timing_dtype"] = case["dtype"]
            summary.append(metrics)
    with (args.run_dir / "results.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved results to {args.run_dir / 'results.csv'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_case"]:
        _, _, case_mode, path, case_device, *case_widths = sys.argv
        run_case(case_mode, Path(path), case_device, list(map(int, case_widths)))
    else:
        main()
