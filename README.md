# SAIA 2133 Coin Segmentation

Classical computer vision pipeline (Python, OpenCV, scikit-image) for coin detection and segmentation using `images/image1.jpg`–`images/image5.jpg`.

## Project Structure

```text
SAIA2133_Coin_Segmentation/
├── images/                     # image1.jpg – image5.jpg (working image: image5.jpg)
├── outputs/
│   ├── task2_preprocessing/
│   ├── task3_features/
│   ├── task4_segmentation/
│   └── task5_pipeline/
├── src/
│   ├── task2_preprocessing.py
│   ├── task3_features.py
│   ├── task4_segmentation.py
│   └── task5_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Requires **Python 3.11–3.13**.

1. **Clone the repository**
   ```bash
   git clone <https://github.com/mdwasifulhoque/SAIA2133_Coin_Segmentation>
   cd SAIA2133_Coin_Segmentation
   ```

2. **Create and activate a virtual environment**
   - Windows (PowerShell):
        ```powershell
      py -3.13 -m venv .venv
      .\.venv\Scripts\Activate.ps1
      ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python -c "import cv2, skimage, numpy, scipy, matplotlib; print('OK | OpenCV:', cv2.__version__, '| skimage:', skimage.__version__, '| NumPy:', numpy.__version__, '| SciPy:', scipy.__version__, '| Matplotlib:', matplotlib.__version__)"
   ```

## Running the Pipeline

Run all scripts from the repository root in order:

```bash
# Task 2: Preprocessing & morphology
python src/task2_preprocessing.py --image images/image5.jpg --others images/image1.jpg images/image2.jpg images/image3.jpg images/image4.jpg

# Task 3: Feature extraction
python src/task3_features.py

# Task 4: Classical image segmentation
python src/task4_segmentation.py

# Task 5: Unified pipeline & generalization test (Images 1–4)
python src/task5_pipeline.py
```

All generated figures and CSV files are saved in the corresponding folders under `outputs/`.
