# DermogramAnalyzer

Automated analysis of scanned canine dermograms for veterinary dermatology research.
Quantifies the percentage of affected skin area from hand-colored dermogram PDFs.

## Project Structure

```
src/dermogram/       # Reusable Python package (image processing pipeline)
notebooks/           # Jupyter notebooks for experimentation
data/                # Input PDFs (not committed — add your own scans here)
templates/           # Reference template images
results/             # Generated outputs (not committed)
tests/               # Unit tests
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. Place your dermogram PDFs in `data/`.
2. Open `notebooks/01_masking_pipeline.ipynb` and run the cells.

## Dependencies

- Python 3.9+
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib
- PyMuPDF (`fitz`)
