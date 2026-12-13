import csv
import math
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import blob_dog, blob_doh, blob_log

# ==========================================
# Configuration & Tunable Parameters
# ==========================================
ORIG_PATH = "images/image5.jpg"
PREP_PATH = "outputs/task2_preprocessing/preprocessed_image5.png"
OUT_DIR = "outputs/task3_features"
os.makedirs(OUT_DIR, exist_ok=True)

# Resize working image max side to keep LoG/DoG/DoH fast on high-res phone photos (set None to disable)
MAX_DIM = 800

# LoG and DoG detect bright blobs on dark backgrounds (DoH detects both).
# Set True if coins are darker than a bright background (e.g., coins on white paper), or None to auto-detect.
INVERT_FOR_BLOBS = False

PARAMS = {
    # 3(a) & 3(c) Edge detection settings
    "sobel_ksize": 3,
    "grad_thresh_1": 40,   # Setting 1 (Sensitive) for Sobel/Prewitt/Roberts binary magnitude
    "grad_thresh_2": 90,   # Setting 2 (Strict) for Sobel/Prewitt/Roberts binary magnitude
    "canny_s1": (50, 150), # Setting 1 (Sensitive): (low_thresh, high_thresh)
    "canny_s2": (100, 220),# Setting 2 (Strict): (low_thresh, high_thresh)

    # 3(b) & 3(c) Harris corner detection settings
    "harris_s1": {"blockSize": 2, "ksize": 3, "k": 0.04, "thresh_ratio": 0.01},  # Sensitive
    "harris_s2": {"blockSize": 5, "ksize": 3, "k": 0.06, "thresh_ratio": 0.05},  # Strict

    # 3(b) & 3(c) Blob detection settings (tuned for coins at MAX_DIM ~ 800px)
    "blob_s1": {"min_sigma": 15, "max_sigma": 85, "num_sigma": 12, "threshold": 0.08, "doh_thresh": 0.008, "overlap": 0.5},  # Sensitive
    "blob_s2": {"min_sigma": 28, "max_sigma": 95, "num_sigma": 12, "threshold": 0.16, "doh_thresh": 0.012, "overlap": 0.25},  # Strict
}


# ==========================================
# Helper Functions
# ==========================================
def resize_keep_aspect(img: np.ndarray, max_dim: int | None) -> np.ndarray:
    if max_dim is None:
        return img
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    scale = max_dim / float(max(h, w))
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def load_inputs() -> tuple[np.ndarray, np.ndarray]:
    orig_bgr = cv2.imread(ORIG_PATH)
    if orig_bgr is None:
        raise FileNotFoundError(
            f"Missing '{ORIG_PATH}'. Place approved Image 5 in images/image5.jpg first."
        )
    orig_gray = resize_keep_aspect(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), MAX_DIM)

    if os.path.exists(PREP_PATH):
        prep_gray = resize_keep_aspect(cv2.imread(PREP_PATH, cv2.IMREAD_GRAYSCALE), MAX_DIM)
    else:
        print(f"[Warning] '{PREP_PATH}' not found yet. Using fallback Bilateral + CLAHE for dry run.")
        bilat = cv2.bilateralFilter(orig_gray, 9, 75, 75)
        prep_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(bilat)

    return orig_gray, prep_gray


def compute_edges(gray: np.ndarray, grad_thresh: int, canny_bounds: tuple[int, int]) -> dict[str, np.ndarray]:
    # 1. Sobel
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=PARAMS["sobel_ksize"])
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=PARAMS["sobel_ksize"])
    sobel_mag = cv2.normalize(np.hypot(sx, sy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, sobel_bin = cv2.threshold(sobel_mag, grad_thresh, 255, cv2.THRESH_BINARY)

    # 2. Prewitt
    kx_p = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky_p = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    px = cv2.filter2D(gray.astype(np.float64), -1, kx_p)
    py = cv2.filter2D(gray.astype(np.float64), -1, ky_p)
    prewitt_mag = cv2.normalize(np.hypot(px, py), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, prewitt_bin = cv2.threshold(prewitt_mag, grad_thresh, 255, cv2.THRESH_BINARY)

    # 3. Roberts Cross
    kx_r = np.array([[1, 0], [0, -1]], dtype=np.float64)
    ky_r = np.array([[0, 1], [-1, 0]], dtype=np.float64)
    rx = cv2.filter2D(gray.astype(np.float64), -1, kx_r)
    ry = cv2.filter2D(gray.astype(np.float64), -1, ky_r)
    roberts_mag = cv2.normalize(np.hypot(rx, ry), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, roberts_bin = cv2.threshold(roberts_mag, grad_thresh, 255, cv2.THRESH_BINARY)

    # 4. Canny
    canny_bin = cv2.Canny(gray, canny_bounds[0], canny_bounds[1])

    return {
        "Sobel": sobel_bin,
        "Prewitt": prewitt_bin,
        "Roberts": roberts_bin,
        "Canny": canny_bin,
    }


def detect_harris(gray: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    gray_f32 = np.float32(gray)
    dst = cv2.cornerHarris(gray_f32, blockSize=cfg["blockSize"], ksize=cfg["ksize"], k=cfg["k"])
    dst = cv2.dilate(dst, None)
    corner_mask = dst > (cfg["thresh_ratio"] * dst.max())

    # Count distinct connected corner clusters
    num_labels, _ = cv2.connectedComponents(corner_mask.astype(np.uint8))
    corner_count = max(0, num_labels - 1)

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    vis[corner_mask] = [255, 0, 0]
    return vis, corner_count


def detect_blobs(gray: np.ndarray, cfg: dict, invert: bool) -> dict[str, np.ndarray]:
    work = (255 - gray) if invert else gray
    norm = work.astype(np.float64) / 255.0

    blobs_log = blob_log(
        norm,
        min_sigma=cfg["min_sigma"],
        max_sigma=cfg["max_sigma"],
        num_sigma=cfg["num_sigma"],
        threshold=cfg["threshold"],
        overlap=cfg["overlap"],
    )
    blobs_dog = blob_dog(
        norm,
        min_sigma=cfg["min_sigma"],
        max_sigma=cfg["max_sigma"],
        threshold=cfg["threshold"],
        overlap=cfg["overlap"],
    )
    # DoH uses a smaller threshold scale internally; scale relative to cfg['threshold']
    blobs_doh = blob_doh(
        gray.astype(np.float64) / 255.0,
        min_sigma=cfg["min_sigma"],
        max_sigma=cfg["max_sigma"],
        num_sigma=cfg["num_sigma"],
        threshold=cfg["doh_thresh"],
        overlap=cfg["overlap"],
    )
    return {"LoG": blobs_log, "DoG": blobs_dog, "DoH": blobs_doh}


def draw_blobs_on_ax(ax, gray: np.ndarray, blobs: np.ndarray, title: str, color: str = "lime") -> None:
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    for y, x, sigma in blobs:
        r = sigma * math.sqrt(2)
        circ = plt.Circle((x, y), r, color=color, linewidth=1.8, fill=False)
        ax.add_patch(circ)
    ax.set_title(f"{title}\n(Detected: {len(blobs)})", fontsize=9, fontweight="bold")
    ax.axis("off")


# ==========================================
# Main Execution Pipeline for Task 3
# ==========================================
def main() -> None:
    orig_gray, prep_gray = load_inputs()

    if INVERT_FOR_BLOBS is None:
        border = np.concatenate([prep_gray[0, :], prep_gray[-1, :], prep_gray[:, 0], prep_gray[:, -1]])
        invert_blobs = bool(np.mean(border) > np.mean(prep_gray))
    else:
        invert_blobs = INVERT_FOR_BLOBS

    metrics_rows = []

    # ------------------------------------------
    # Task 3(a): Edge Detection Comparison (Preprocessed Image 5)
    # ------------------------------------------
    edges_prep_s1 = compute_edges(prep_gray, PARAMS["grad_thresh_1"], PARAMS["canny_s1"])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=200)
    fig.suptitle("Task 3(a): Edge Detectors on Preprocessed Image 5", fontsize=12, fontweight="bold")

    labels_3a = {
        "Sobel": f"Sobel (k=3, T={PARAMS['grad_thresh_1']})",
        "Prewitt": f"Prewitt (3x3, T={PARAMS['grad_thresh_1']})",
        "Roberts": f"Roberts (2x2, T={PARAMS['grad_thresh_1']})",
        "Canny": f"Canny {PARAMS['canny_s1']}",
    }
    for ax, (name, edge_map) in zip(axes, edges_prep_s1.items()):
        density = 100.0 * np.count_nonzero(edge_map) / edge_map.size
        metrics_rows.append(["3a_Edge", "Preprocessed", name, labels_3a[name], f"{density:.2f}% edge px"])
        ax.imshow(edge_map, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{labels_3a[name]}\nEdge Density: {density:.2f}%", fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(OUT_DIR, "3a_edge_detectors.png"))
    plt.close(fig)

    # ------------------------------------------
    # Task 3(b): Corner & Blob Detection (Preprocessed Image 5)
    # ------------------------------------------
    harris_vis, harris_cnt = detect_harris(prep_gray, PARAMS["harris_s1"])
    blobs_prep_s1 = detect_blobs(prep_gray, PARAMS["blob_s1"], invert=invert_blobs)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), dpi=200)
    fig.suptitle("Task 3(b): Corner & Blob Detection on Preprocessed Image 5", fontsize=12, fontweight="bold")

    axes[0].imshow(harris_vis)
    h_cfg = PARAMS["harris_s1"]
    axes[0].set_title(
        f"Harris (bs={h_cfg['blockSize']}, k={h_cfg['k']}, tr={h_cfg['thresh_ratio']})\nClusters: {harris_cnt}",
        fontsize=9,
        fontweight="bold",
    )
    axes[0].axis("off")
    metrics_rows.append(["3b_Corner", "Preprocessed", "Harris", str(h_cfg), f"{harris_cnt} clusters"])

    b_cfg = PARAMS["blob_s1"]
    for idx, (b_name, b_arr) in enumerate(blobs_prep_s1.items(), start=1):
        title = f"{b_name} (σ={b_cfg['min_sigma']}-{b_cfg['max_sigma']}, T={b_cfg['threshold']})"
        draw_blobs_on_ax(axes[idx], prep_gray, b_arr, title)
        metrics_rows.append(["3b_Blob", "Preprocessed", b_name, str(b_cfg), f"{len(b_arr)} blobs"])

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(OUT_DIR, "3b_corners_and_blobs.png"))
    plt.close(fig)

    # ------------------------------------------
    # Task 3(c): Parameter Study (Original vs Preprocessed, 2 Settings per Family)
    # ------------------------------------------
    # 1) Edge Family Parameter Study (Canny Setting 1 vs Setting 2 on Original & Preprocessed)
    edges_orig_s1 = compute_edges(orig_gray, PARAMS["grad_thresh_1"], PARAMS["canny_s1"])
    edges_orig_s2 = compute_edges(orig_gray, PARAMS["grad_thresh_2"], PARAMS["canny_s2"])
    edges_prep_s2 = compute_edges(prep_gray, PARAMS["grad_thresh_2"], PARAMS["canny_s2"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=200)
    fig.suptitle("Task 3(c) Parameter Study — Edge Family (Canny)", fontsize=12, fontweight="bold")
    edge_grid = [
        (axes[0, 0], edges_orig_s1["Canny"], f"Original | Canny S1 {PARAMS['canny_s1']}"),
        (axes[0, 1], edges_orig_s2["Canny"], f"Original | Canny S2 {PARAMS['canny_s2']}"),
        (axes[1, 0], edges_prep_s1["Canny"], f"Preprocessed | Canny S1 {PARAMS['canny_s1']}"),
        (axes[1, 1], edges_prep_s2["Canny"], f"Preprocessed | Canny S2 {PARAMS['canny_s2']}"),
    ]
    for ax, emap, label in edge_grid:
        dens = 100.0 * np.count_nonzero(emap) / emap.size
        metrics_rows.append(["3c_Edge_Study", label.split(" | ")[0], "Canny", label, f"{dens:.2f}% edge px"])
        ax.imshow(emap, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{label}\nEdge Density: {dens:.2f}%", fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "3c_param_study_edges.png"))
    plt.close(fig)

    # 2) Corner Family Parameter Study (Harris S1 vs S2 on Original & Preprocessed)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=200)
    fig.suptitle("Task 3(c) Parameter Study — Corner Family (Harris)", fontsize=12, fontweight="bold")
    corner_cases = [
        (axes[0, 0], orig_gray, PARAMS["harris_s1"], "Original | Harris S1 (Sensitive)"),
        (axes[0, 1], orig_gray, PARAMS["harris_s2"], "Original | Harris S2 (Strict)"),
        (axes[1, 0], prep_gray, PARAMS["harris_s1"], "Preprocessed | Harris S1 (Sensitive)"),
        (axes[1, 1], prep_gray, PARAMS["harris_s2"], "Preprocessed | Harris S2 (Strict)"),
    ]
    for ax, img_in, cfg, label in corner_cases:
        vis, cnt = detect_harris(img_in, cfg)
        metrics_rows.append(["3c_Corner_Study", label.split(" | ")[0], "Harris", str(cfg), f"{cnt} clusters"])
        ax.imshow(vis)
        ax.set_title(f"{label}\nbs={cfg['blockSize']}, k={cfg['k']}, tr={cfg['thresh_ratio']} | Clusters: {cnt}", fontsize=9, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "3c_param_study_corners.png"))
    plt.close(fig)

# 3) Blob Family Parameter Study (LoG & DoH across S1 vs S2 on Original & Preprocessed)
    blobs_orig_s1 = detect_blobs(orig_gray, PARAMS["blob_s1"], invert=invert_blobs)
    blobs_orig_s2 = detect_blobs(orig_gray, PARAMS["blob_s2"], invert=invert_blobs)
    blobs_prep_s2 = detect_blobs(prep_gray, PARAMS["blob_s2"], invert=invert_blobs)

    s1, s2 = PARAMS["blob_s1"], PARAMS["blob_s2"]
    s1_lbl = f"σ={s1['min_sigma']}-{s1['max_sigma']}, T={s1['threshold']}"
    s2_lbl = f"σ={s2['min_sigma']}-{s2['max_sigma']}, T={s2['threshold']}"
    d1_lbl = f"σ={s1['min_sigma']}-{s1['max_sigma']}, T={s1['doh_thresh']}"
    d2_lbl = f"σ={s2['min_sigma']}-{s2['max_sigma']}, T={s2['doh_thresh']}"

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=200)
    fig.suptitle("Task 3(c) Parameter Study — Blob Family (LoG & DoH)", fontsize=12, fontweight="bold")
    blob_grid = [
        (axes[0, 0], orig_gray, blobs_orig_s1["LoG"], f"Orig | LoG S1 ({s1_lbl})"),
        (axes[0, 1], orig_gray, blobs_orig_s2["LoG"], f"Orig | LoG S2 ({s2_lbl})"),
        (axes[0, 2], orig_gray, blobs_orig_s1["DoH"], f"Orig | DoH S1 ({d1_lbl})"),
        (axes[0, 3], orig_gray, blobs_orig_s2["DoH"], f"Orig | DoH S2 ({d2_lbl})"),
        (axes[1, 0], prep_gray, blobs_prep_s1["LoG"], f"Prep | LoG S1 ({s1_lbl})"),
        (axes[1, 1], prep_gray, blobs_prep_s2["LoG"], f"Prep | LoG S2 ({s2_lbl})"),
        (axes[1, 2], prep_gray, blobs_prep_s1["DoH"], f"Prep | DoH S1 ({d1_lbl})"),
        (axes[1, 3], prep_gray, blobs_prep_s2["DoH"], f"Prep | DoH S2 ({d2_lbl})"),
    ]
    for ax, img_in, b_arr, label in blob_grid:
        metrics_rows.append(["3c_Blob_Study", label.split(" | ")[0], label.split(" | ")[1], label, f"{len(b_arr)} blobs"])
        draw_blobs_on_ax(ax, img_in, b_arr, label)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "3c_param_study_blobs.png"))
    plt.close(fig)

    # Save quantitative metrics summary CSV
    csv_path = os.path.join(OUT_DIR, "task3_metrics_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Subtask", "Image_Version", "Method", "Parameters", "Metric_Result"])
        writer.writerows(metrics_rows)

    print("Task 3 complete! Generated 5 figures + task3_metrics_summary.csv in:", OUT_DIR)


if __name__ == "__main__":
    main()