"""Load ImageNet validation data and reproduce the saved calibration split."""

from pathlib import Path

from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder, ImageNet
from torchvision.models import ViT_B_16_Weights


def imagenet_split(root, manifest):
    transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    val = root / "val"
    if val.is_dir() and any(path.is_dir() for path in val.iterdir()):
        validation = ImageFolder(val, transform=transform)
    else:
        validation = ImageNet(root, split="val", transform=transform)
    if len(validation) != 50_000 or len(validation.classes) != 1000:
        raise ValueError("Expected the 50,000 ImageNet validation images and 1,000 classes")

    by_name = {Path(path).name: i for i, (path, _) in enumerate(validation.samples)}
    calibration_names = manifest.read_text(encoding="utf-8").splitlines()
    if len(by_name) != len(validation):
        raise ValueError("ImageNet validation filenames must be unique")
    if len(calibration_names) != 8192 or len(set(calibration_names)) != 8192:
        raise ValueError("The calibration manifest must contain 8,192 unique filenames")
    missing = [name for name in calibration_names if name not in by_name]
    if missing:
        raise ValueError(f"Missing calibration image: {missing[0]}")
    calibration = [by_name[name] for name in calibration_names]
    selected = set(calibration)
    evaluation = [i for i in range(len(validation)) if i not in selected]
    return Subset(validation, calibration), Subset(validation, evaluation)


def image_loader(dataset, batch_size, workers, device):
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                      pin_memory=device.type == "cuda", persistent_workers=workers > 0)
