import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAX_DIM = 800
MIN_AREA = 100  # blobs smaller than this (pixels) count as specks
OUT = Path("outputs/task2_preprocessing")


def load(path):
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def save(name, img):
    cv2.imwrite(str(OUT / name), img)


def grid(images, titles, name, cols, suptitle=None):
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, title in zip(axes.flat, images, titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95] if suptitle else None)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def histogram_figure(images, titles, suptitle=None):
    fig, axes = plt.subplots(2, len(images), figsize=(5 * len(images), 7))
    for i, (im, title) in enumerate(zip(images, titles)):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title)
        axes[0, i].axis("off")
        axes[1, i].hist(im.ravel(), bins=256, range=(0, 256))
        axes[1, i].set_xlabel("Intensity")
        axes[1, i].set_ylabel("Pixel count")
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95] if suptitle else None)
    fig.savefig(OUT / "2a_histograms.png", dpi=200)
    plt.close(fig)


def otsu(gray):
    t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    inverted = border.mean() > 127  # coins must be white
    if inverted:
        mask = cv2.bitwise_not(mask)
    return t, mask, inverted


def count_blobs(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:n, cv2.CC_STAT_AREA]
    return int((areas >= MIN_AREA).sum()), int((areas < MIN_AREA).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="images/image5.jpg")
    ap.add_argument("--others", nargs="*", default=[], help="Images 1-4, in order")
    args, _ = ap.parse_known_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # Task 1(a): original resolutions, before resizing (add sources by hand)
    labelled = [(f"Image {i}", p) for i, p in enumerate(args.others, 1)]
    labelled.append(("Image 5", args.image))
    with open(OUT / "1a_dataset_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Label", "File", "Width", "Height", "Source"])
        for label, p in labelled:
            h, wd = load(p).shape[:2]
            w.writerow([label, Path(p).name, wd, h, ""])

    img = load(args.image)
    h, wd = img.shape[:2]
    scale = MAX_DIM / max(h, wd)
    img = cv2.resize(img, (round(wd * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    print(f"Original {wd}x{h} -> working {img.shape[1]}x{img.shape[0]} (width x height)")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    save("2_gray.png", gray)

    # 2(a): contrast enhancement on the grayscale image
    he = cv2.equalizeHist(gray)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_only = clahe_op.apply(gray)
    save("2a_he.png", he)
    save("2a_clahe.png", clahe_only)
    histogram_figure([gray, he, clahe_only], ["Grayscale", "Global HE", "CLAHE (2.0, 8x8)"],
                     "Task 2(a): Contrast enhancement, HE vs CLAHE, with histograms")
    print("2(a) mean / std / % pixels >= 250")
    for name, im in [("gray", gray), ("HE", he), ("CLAHE", clahe_only)]:
        print(f"  {name:6s} {im.mean():6.1f} {im.std():6.1f} {100 * (im >= 250).mean():6.2f}")

    # 2(b): filter comparison on the grayscale image (before CLAHE)
    gauss = cv2.GaussianBlur(gray, (5, 5), 1.5)
    bil = cv2.bilateralFilter(gray, 9, 75, 75)
    save("2b_gaussian.png", gauss)
    save("2b_bilateral.png", bil)
    images = [gray, gauss, bil]
    titles = ["Grayscale input", "Gaussian 5x5, sigma=1.5", "Bilateral d=9, 75, 75"]
    ch, cw = gray.shape
    crop = (slice(ch // 3, 2 * ch // 3), slice(cw // 3, 2 * cw // 3))  # move onto a rim if needed
    grid(images + [i[crop] for i in images], titles + [t + " (zoom)" for t in titles],
         "2b_filters.png", 3, "Task 2(b): Spatial filtering, Gaussian vs Bilateral")

    # Reference rim/background pixels (from a lightly smoothed Otsu mask), same for all images
    _, ref, _ = otsu(cv2.GaussianBlur(gray, (5, 5), 1.5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    background = cv2.dilate(ref, k15) == 0
    rim = cv2.morphologyEx(ref, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    print("2(b) background noise (lower is better) / rim gradient (higher is better)")
    base_noise = base_rim = None
    for title, im in zip(titles, images):
        f = im.astype(np.float32)
        noise = (f - cv2.GaussianBlur(f, (0, 0), 3))[background].std()
        grad = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
        rim_val = grad[rim].mean()
        if base_noise is None:
            base_noise, base_rim = noise, rim_val
        print(f"  {title:26s} noise {noise:6.2f} ({100 * (1 - noise / base_noise):4.0f}% less)"
              f"  rim {rim_val:6.1f} ({100 * rim_val / base_rim:4.0f}% kept)")

    # Standardised output for Task 3: Bilateral -> CLAHE
    final = clahe_op.apply(bil)
    save("preprocessed_image5.png", final)
    save("2ab_final_bilateral_then_clahe.png", final)
    grid([gray, final], ["Grayscale", "Final: Bilateral -> CLAHE"], "2_final_before_after.png", 2,
         "Task 2: Final preprocessing, Bilateral then CLAHE (input for Task 3)")

    # 2(c): Otsu on the preprocessed image, then morphology
    t, mask, inverted = otsu(final)
    save("2c_otsu.png", mask)
    grid([final, mask], ["Preprocessed image", f"Otsu binary mask (T = {t:.0f})"], "2c_otsu_binary.png", 2,
         "Task 2(c): Binarisation with Otsu global thresholding")
    print(f"2(c) Otsu T = {t:.0f}, inverted = {inverted}")
    ops = {
        "erosion": lambda m, k: cv2.erode(m, k),
        "dilation": lambda m, k: cv2.dilate(m, k),
        "opening": lambda m, k: cv2.morphologyEx(m, cv2.MORPH_OPEN, k),
        "closing": lambda m, k: cv2.morphologyEx(m, cv2.MORPH_CLOSE, k),
    }
    results, names = {}, []
    for size in (3, 7):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        for op, fn in ops.items():
            name = f"{op} {size}x{size}"
            results[name] = fn(mask, kernel)
            names.append(name)
            save(f"2c_{op}_{size}x{size}.png", results[name])
    grid([results[n] for n in names], names, "2c_morphology.png", 4,
         f"Task 2(c): Morphological operations on the Otsu mask (T = {t:.0f}), elliptical kernels 3x3 and 7x7")
    base_fg = (mask > 0).mean() * 100
    with open(OUT / "2c_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Result", f"Blobs >={MIN_AREA}px", f"Specks <{MIN_AREA}px",
                    "Foreground %", "Change vs Otsu %"])
        print("  result / blobs / specks / foreground % / change vs Otsu")
        for name, m in [("otsu", mask)] + [(n, results[n]) for n in names]:
            fg = (m > 0).mean() * 100
            row = [name, *count_blobs(m), round(fg, 2), round(100 * (fg - base_fg) / base_fg, 1)]
            w.writerow(row)
            print("  ", row)
    print(f"Saved everything in {OUT}/ ; hand preprocessed_image5.png to Task 3")


if __name__ == "__main__":
    main()