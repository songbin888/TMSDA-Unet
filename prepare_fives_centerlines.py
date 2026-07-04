import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects, skeletonize


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
LABEL_DIR_CANDIDATES = ["Ground truth", "annotations", "masks"]


def _as_binary(mask, threshold):
    return np.asarray(mask) > threshold


def _remove_small_centerline_components(centerline, min_size):
    if min_size <= 1 or not centerline.any():
        return centerline
    labels, count = ndi.label(centerline, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return centerline
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def _neighbor_count(padded, y, x):
    window = padded[y - 1:y + 2, x - 1:x + 2]
    return int(window.sum() - padded[y, x])


def _component_count(mask):
    _, count = ndi.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    return count


def _can_remove_simple_point(padded, y, x):
    if not padded[y, x]:
        return False
    if _neighbor_count(padded, y, x) <= 1:
        return False

    window = padded[y - 1:y + 2, x - 1:x + 2].copy()
    before_neighbors = window.copy()
    before_neighbors[1, 1] = False
    if _component_count(before_neighbors) == 0:
        return False

    window[1, 1] = False
    return _component_count(window) <= _component_count(before_neighbors)


def _remove_2x2_blocks(centerline, max_iterations=100):
    line = centerline.astype(bool).copy()
    for _ in range(max_iterations):
        blocks = (
            line[:-1, :-1] &
            line[1:, :-1] &
            line[:-1, 1:] &
            line[1:, 1:]
        )
        coords = np.argwhere(blocks)
        if coords.size == 0:
            break

        changed = False
        padded = np.pad(line, 1, mode="constant", constant_values=False)
        for y, x in coords:
            candidates = [(y, x), (y + 1, x), (y, x + 1), (y + 1, x + 1)]
            candidates = sorted(
                candidates,
                key=lambda point: _neighbor_count(padded, point[0] + 1, point[1] + 1),
                reverse=True,
            )
            for cy, cx in candidates:
                py, px = cy + 1, cx + 1
                if _can_remove_simple_point(padded, py, px):
                    line[cy, cx] = False
                    changed = True
                    break
        if not changed:
            break
    return line


def skeletonize_mask(mask, threshold=0, min_object_size=4, min_centerline_size=4):
    vessel = _as_binary(mask, threshold)
    if not vessel.any():
        return np.zeros_like(vessel, dtype=np.uint8)

    if min_object_size > 1:
        vessel = remove_small_objects(vessel, min_size=min_object_size, connectivity=2)
    if not vessel.any():
        return np.zeros_like(vessel, dtype=np.uint8)

    centerline = skeletonize(vessel, method="lee") > 0
    centerline = _remove_2x2_blocks(centerline)
    centerline = _remove_small_centerline_components(centerline, min_centerline_size)
    centerline &= vessel
    return centerline.astype(np.uint8) * 255


def find_gt_dir(root, split):
    split_root = root / split
    for name in LABEL_DIR_CANDIDATES:
        gt_dir = split_root / name
        if gt_dir.exists():
            return gt_dir
    return split_root / LABEL_DIR_CANDIDATES[0]


def generate_split(
    root,
    split,
    threshold=0,
    min_object_size=4,
    min_centerline_size=4,
    overwrite=True,
):
    root = Path(root)
    gt_dir = find_gt_dir(root, split)
    if not gt_dir.exists():
        return 0

    out_dir = root / split / "centerlines"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted([p for p in gt_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES])

    for index, path in enumerate(paths, 1):
        out_path = out_dir / f"{path.stem}.png"
        if out_path.exists() and not overwrite:
            continue
        mask = np.asarray(Image.open(path).convert("L"))
        centerline = skeletonize_mask(
            mask,
            threshold=threshold,
            min_object_size=min_object_size,
            min_centerline_size=min_centerline_size,
        )
        Image.fromarray(centerline).save(out_path)
        if index % 100 == 0 or index == len(paths):
            print(f"{split}/centerlines: {index}/{len(paths)}")
    return len(paths)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate single-pixel vessel centerline labels from binary segmentation masks."
    )
    parser.add_argument("--root", default="/mnt/data1/alg/HMX/code/AMSUnet/RITE", help="dataset root with train/test annotations")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test", "validation"],
        help="dataset splits to process",
    )
    parser.add_argument("--threshold", default=0, type=int, help="foreground threshold for mask pixels")
    parser.add_argument("--min-object-size", default=4, type=int, help="remove mask components smaller than this")
    parser.add_argument(
        "--min-centerline-size",
        default=4,
        type=int,
        help="remove centerline components smaller than this",
    )
    parser.add_argument("--no-overwrite", action="store_true", help="keep existing centerline files")
    return parser.parse_args()


def main(args):
    root = Path(args.root)
    total = 0
    for split in args.splits:
        total += generate_split(
            root,
            split,
            threshold=args.threshold,
            min_object_size=args.min_object_size,
            min_centerline_size=args.min_centerline_size,
            overwrite=not args.no_overwrite,
        )
    print(f"Done: {root} ({total} masks)")


if __name__ == "__main__":
    main(parse_args())
