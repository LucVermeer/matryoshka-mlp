import os
import json
from PIL import Image
from collections import Counter


def inspect_directory(path):
    file_types = Counter()
    num_files = 0
    sample_images = []

    for root, dirs, files in os.walk(path):
        for file in files:
            num_files += 1
            ext = file.split(".")[-1]
            file_types[ext] += 1

            # Collect sample images for inspection
            if ext.lower() in ["jpg", "jpeg", "png"]:
                if (
                    len(sample_images) < 5
                ):  # Adjust this number based on how many samples you want
                    sample_images.append(os.path.join(root, file))

    return {
        "total_files": num_files,
        "file_types": dict(file_types),
        "sample_images": sample_images,
    }


def display_image(path):
    with Image.open(path) as img:
        img.show()


imagenet_path = "/scratch-nvme/ml-datasets/imagenet/"
info = inspect_directory(imagenet_path)

# Displaying information
print(json.dumps(info, indent=4))

# Optionally, display some sample images
for img_path in info["sample_images"]:
    display_image(img_path)
