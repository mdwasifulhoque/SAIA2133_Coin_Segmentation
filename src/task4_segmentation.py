"""Run the six Task 4 segmentation trials on the frozen Task 2 PNG."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def fill_holes(mask):
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, None, (0, 0), 255)
    return mask | cv2.bitwise_not(padded[1:-1, 1:-1])


def watershed(gray, clean_mask, distance, fraction):
    _, peaks = cv2.threshold(distance, fraction * distance.max(), 255, cv2.THRESH_BINARY)
    marker_count, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    outer_mask = cv2.dilate(clean_mask, ellipse(3), iterations=2)
    markers += 1
    markers[(outer_mask > 0) & (peaks == 0)] = 0
    cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)
    labels = np.where((markers > 1) & (clean_mask > 0), markers - 1, 0)
    return labels, marker_count - 1


def edge_mask(gray, low, high):
    edges = cv2.Canny(gray, low, high, apertureSize=3, L2gradient=False)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ellipse(5))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    return mask


def run(gray, output_dir):
    threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    opened = {
        size: cv2.morphologyEx(binary, cv2.MORPH_OPEN, ellipse(size))
        for size in (3, 7)
    }
    clean = fill_holes(cv2.morphologyEx(opened[3], cv2.MORPH_CLOSE, ellipse(7)))
    distance = cv2.distanceTransform(clean, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    trials = [
        (f'otsu_{size}', f'Otsu T={threshold:g} + elliptical opening {size}×{size}', mask, None)
        for size, mask in opened.items()
    ]
    for fraction in (0.40, 0.65):
        labels, count = watershed(gray, clean, distance, fraction)
        name = f'watershed_{round(fraction * 100)}'
        title = (
            f'Marker-controlled Watershed • {fraction:.2f} × max distance ({count} markers)\n'
            f'Otsu T={threshold:g}, open 3×3, close 7×7, hole fill, dilate 3×3 ×2'
        )
        trials.append((name, title, np.uint8(labels > 0) * 255, labels))
        np.save(output_dir / f'{name}_labels.npy', labels)
    for low, high in ((50, 150), (100, 220)):
        title = f'Canny ({low}, {high}) + elliptical closing 5×5\nExternal contours + fill'
        trials.append((f'canny_{low}_{high}', title, edge_mask(gray, low, high), None))

    fig, axes = plt.subplots(3, 2, figsize=(11, 13), layout='constrained')
    for ax, (name, title, mask, labels) in zip(axes.flat, trials):
        cv2.imwrite(str(output_dir / f'{name}.png'), mask)
        if labels is None:
            ax.imshow(mask, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        else:
            colors = plt.get_cmap('tab20')(np.arange(20))
            palette = np.vstack(([0, 0, 0, 1], colors))
            color_indices = np.where(labels > 0, (labels - 1) % 20 + 1, 0)
            ax.imshow(palette[color_indices], interpolation='nearest')
        ax.set_title(title, fontsize=10)
        ax.axis('off')
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = sorted(stats[1:, cv2.CC_STAT_AREA], reverse=True)
        print(f'{name}: foreground pixels={np.count_nonzero(mask)}, '
              f'components={len(areas)}, largest areas={areas[:8]}')
    fig.savefig(output_dir / 'task4_comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/task4_segmentation'))
    args = parser.parse_args()
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error(f'Could not read {args.image}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run(gray, args.output_dir)
