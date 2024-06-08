from pathlib import Path
import os

# Paths: can be overridden via environment variables.
DATA_PATH = Path(
    os.getenv("IMAGENET_DATA", "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val")
)
LABEL_PATH = Path(
    os.getenv("IMAGENET_LABELS", "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val")
)
CLASSES_FILE = Path(
    os.getenv("IMAGENET_CLASSES", "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt")
)

# Default weights path (used by reorder/eval scripts).
DEFAULT_WEIGHTS = Path(os.getenv("VIT_WEIGHTS", "weights/vit_b_16_mat.pth"))

# Model defaults.
NUM_LAYERS = 12
IMAGE_SIZE = 224

# KFAC damping to stabilize Fisher factors; override with KFAC_DAMPING env var.
KFAC_DAMPING = float(os.getenv("KFAC_DAMPING", "1e-3"))
