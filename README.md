# NEU-DET steel defect inspection

One notebook trains and evaluates everything, one Streamlit app shows it.

```
NEU_DET_Project/
  NEU_DET_Pipeline.ipynb   run this first (all code in one place)
  app.py                   streamlit run app.py
  dataset/                 put the NEU-DET class folders here (see dataset/README.txt)
  results/                 created by the notebook: models, summary.csv, plots
  requirements.txt
```

## Run

1. `pip install -r requirements.txt` (Python 3.10 to 3.12)
2. Put the dataset in `dataset/` (`python sort_dataset.py "path/to/NEU-DET"` does the sorting).
3. Open `NEU_DET_Pipeline.ipynb` and run all cells (a GPU, for example Google Colab, makes the ResNet50 part much faster).
4. `streamlit run app.py`

## What ends up in `results/`

| File | What it is |
| --- | --- |
| `dual_head_resnet50.keras` | trained ResNet50 (defect class + severity) |
| `classical_glcm.joblib`, `classical_hog.joblib`, `classical_hog_glcm.joblib` | classical Random Forest + Ridge models |
| `summary.csv` | accuracy, F1, MAE, MSE, R² for every model on cv_mean, val and test |
| `splits.npz` | which images are train / val / test (used by the app's "random test image" button) |
| `cm_*.png`, `severity_*.png`, `training_curves.png`, `samples.png`, `augmentation_preview.png` | plots |

## Notes

- Split, features and models use seed 42, so the classical results should match the report.
- `USE_AUG_FOR_DL` (notebook settings) decides whether ResNet50 also trains on the augmented copies. The classical models always do.
- The severity score is synthetic (pixel variance + Canny edge density), not a measured defect depth.
- `dual_head_resnet50.keras` is about 100 MB. For GitHub use Git LFS, or host it and set the `MODEL_URL` environment variable; the app downloads it only if the file is missing.
