"""Rasterize the forward 3DE4 R5 grid in the isolated VISOL Python 3 runtime."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np


def render(plate, grid_file, target, size, input_size, output_x, output_y):
    image = cv2.imread(plate, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    w, h = input_size
    if image is None or image.shape[:2] != (h, w):
        raise ValueError(f"Unreadable JPEG or unexpected dimensions: {plate}")

    field = np.asarray(json.loads(Path(grid_file).read_text(encoding="ascii")), dtype=np.float32)
    rows, cols, _ = field.shape
    field_scale_x = (cols - 1) / w
    field_scale_y = (rows - 1) / h
    # Bound the displacement gradient so fixed-point inverse mapping converges.
    slope_x = np.abs(np.diff(field, axis=1)).max(axis=(0, 1)) * field_scale_x
    slope_y = np.abs(np.diff(field, axis=0)).max(axis=(0, 1)) * field_scale_y
    if max(slope_x + slope_y) >= 0.75:
        raise ValueError(f"Rolling shutter grid deforms too strongly to invert safely: {plate}")

    # JPEG coordinate zero is a pixel center; the sampled 3DE domain starts half a pixel before it.
    source_x, source_y = output_x, output_y
    for _ in range(20):
        displacement = cv2.remap(
            field, (source_x + 0.5) * field_scale_x, (source_y + 0.5) * field_scale_y,
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        next_x = output_x - displacement[:, :, 0]
        next_y = output_y - displacement[:, :, 1]
        residual = max(np.max(np.abs(source_x - next_x)), np.max(np.abs(source_y - next_y)))
        source_x, source_y = next_x, next_y
        if residual <= 0.08:
            break
    else:
        raise ValueError(f"Rolling shutter inverse did not converge: {plate}")

    result = cv2.remap(image, source_x, source_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    if not cv2.imwrite(str(target), result, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Could not write {target}")


def main(path):
    cv2.setNumThreads(2)
    manifest = json.loads(Path(path).read_text(encoding="ascii"))
    size, input_size = manifest["size"], manifest["input_size"]
    coords = [np.arange(out, dtype=np.float32) - (out - src) // 2
              for out, src in zip(size, input_size)]
    output_x, output_y = np.meshgrid(*coords)
    for index, (plate, filename, grid_file) in enumerate(manifest["jobs"], 1):
        target = Path(manifest["output"]) / filename
        render(plate, grid_file, target, size, input_size, output_x, output_y)
        Path(manifest["status"]).write_text(str(index), encoding="ascii")


if __name__ == "__main__":
    main(sys.argv[1])