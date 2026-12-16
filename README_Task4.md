# Task 4 — Classical Image Segmentation

Run this command from the root of the group repository after placing the script in `src/`.

```bash
python src/task4_segmentation.py outputs/task2_preprocessing/preprocessed_image5.png
```

The command uses Python with OpenCV, NumPy and Matplotlib. It was tested with OpenCV 5.1.0 on the 600 × 800 grayscale PNG supplied from Task 2. It writes six binary masks, two Watershed label arrays and a labeled comparison figure into `outputs/task4_segmentation/`. The `.npy` files store integer instance IDs with background set to zero. The colored panels display these instance labels. The script uses the same Task 2 PNG for all six trials.

## Visual scoring

Use a scale from 1 (poor) to 5 (excellent). Boundary clarity includes the outer rims and the separation line between nearby coins. Noise suppression assesses isolated false foreground outside the coins. Target completeness assesses how much of the visible coin area the mask retains, including dark interior regions. Review these visual scores against Image 5 before using them in your report. No ground-truth mask was supplied for IoU or Dice.

The five coins are the reference count from visual inspection. Mask connectivity alone can be misleading. For example, Otsu with a 7 × 7 opening creates five large regions and an extra fragment, while Canny fills the five visible coin surfaces but merges the two pairs into three components.

## Handoff

Place `src/task4_segmentation.py` in the repository's `src/` folder and the results under `outputs/task4_segmentation/`. The evaluation CSV can be used to draft the Task 4 comparison table. Put the final report analysis in your own words and declare the actual use of ChatGPT for code, experiment execution and initial visual evaluation as required by the blueprint.
