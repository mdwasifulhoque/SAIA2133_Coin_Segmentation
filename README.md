# SAIA 2133 Computer Vision — Case Study 2: Coin Detection and Segmentation

Classical computer vision pipeline (Python, OpenCV, scikit-image) for detecting and segmenting coins of varying sizes, including touching coins, from complex backgrounds.

## Setup & Reproduction
1. Create and activate a virtual environment:
   ```bash
   py -3.13 -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
Then run:
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python -c "import cv2, skimage, numpy, scipy, matplotlib; print('Setup OK | OpenCV:', cv2.__version__, '| skimage:', skimage.__version__)"