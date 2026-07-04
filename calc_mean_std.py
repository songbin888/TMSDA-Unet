import argparse
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def iter_image_files(image_dir):
    return sorted(
        path
        for path in Path(image_dir).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def compute_mean_std(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image path is not a directory: {image_dir}")

    image_paths = iter_image_files(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in: {image_dir}")

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        array = np.asarray(image, dtype=np.float64) / 255.0
        pixels = array.reshape(-1, 3)
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += np.square(pixels).sum(axis=0)
        pixel_count += pixels.shape[0]

    mean = channel_sum / pixel_count
    variance = channel_sq_sum / pixel_count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))
    return mean, std, len(image_paths)


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate RGB mean and std for training images.")
    parser.add_argument("--data-path", default="./RITE", help="dataset root, e.g. ./HRF or ./DRIVE")
    parser.add_argument("--split", default="train", help="dataset split to use, default: train")
    parser.add_argument(
        "--image-dir",
        default="",
        help="explicit image directory; overrides --data-path and --split",
    )
    return parser.parse_args()


def format_tuple(values):
    return "(" + ", ".join(f"{value:.6f}" for value in values) + ")"


def main():
    args = parse_args()
    image_dir = Path(args.image_dir) if args.image_dir else Path(args.data_path) / args.split / "images"
    mean, std, image_count = compute_mean_std(image_dir)

    print(f"Image directory: {image_dir}")
    print(f"Image count: {image_count}")
    print(f"mean = {format_tuple(mean)}")
    print(f"std = {format_tuple(std)}")


if __name__ == "__main__":
    main()
