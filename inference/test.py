import sys
from pathlib import Path

if __name__ == "__main__":
    current_dir = Path(__file__).resolve().parent
    root_dir = current_dir.parent
    sys.path.append(str(root_dir))
