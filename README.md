# Deep Learning Exoplanet Finder

A 1D CNN that scores Kepler transit signals by how likely they are to be planets. CIA 1 project, built from `Exoplanet_Finder_Presentation.pptx`.

## Results (test stars never used for training or tuning)

**Light curves: 210 signals, half of them planet candidates**

| Model | Precision | Recall | F1 | ROC-AUC (95 % interval) | False alarms |
|---|---|---|---|---|---|
| BLS baseline | 0.615 | 0.941 | 0.744 | 0.671 (0.586 to 0.746) | 60 |
| CNN, slide-5 design | 0.817 | 0.873 | 0.844 | 0.883 (0.834 to 0.929) | 20 |
| **CNN, dual view** | **0.855** | **0.922** | **0.887** | **0.952 (0.921 to 0.978)** | **16** |

**Catalogue features (15,737 labelled signals):** ROC-AUC 0.973 for the MLP, 0.973 for XGBoost, 0.970 for Random Forest, 0.940 for Logistic Regression.

The scores rank candidates for checking. They do not confirm planets.

## Files

| File | What it is |
|---|---|
| `Exoplanet_Finder_Final.ipynb` | The whole project in one commented notebook, with its Colab outputs |
| `model_training.py` | Feature preparation and model training only |
| `app.py`, `.streamlit/config.toml` | Streamlit frontend and its colours |
| `Exoplanet_Finder_Code.pdf` | Printable listing of the notebook code and `app.py` |
| `Model_Training_Code.pdf` | Printable listing of `model_training.py` |
| `Model_Training_Explained.pdf` | Slide-style explanation of `model_training.py` |
| `screenshots/`, `models/` | Charts and metrics, trained models |
| `data/` | NASA labels, light-curve index, processed light curves |
| `src/` | Scripts that build the notebook and PDFs, plus the light-curve downloader |

`Exoplanet_Finder.ipynb` and `exoplanet_results/` are the first version from November. Its models were trained without a fixed seed, so its numbers differ slightly.

## Run the frontend

```powershell
pip install -r requirements.txt
```
```powershell
python -m streamlit run app.py
```

The first start can take up to a minute while TensorFlow loads. After that, pages open in about a second. Restart the app after changing its code.

| Page | What it shows |
|---|---|
| Candidates | Signals ranked by the dual-view CNN. Pick one to see its light curve, scores and NASA label |
| Check your data | Type a signal's measurements (scored by the MLP) or upload a light curve as CSV or FITS (cleaned, folded and scored by both CNNs). `data/example_light_curve.csv` is a file to try |
| Results | False alarms, ROC-AUC with intervals, and all metrics |
| How it works | The method, the fairness checks and the limits |

## Run the notebook

In Google Colab: upload the notebook, upload `q1_q17_dr24_tce_2026.11.22_04.41.55.csv` in the Files panel, then *Runtime > Run all*. It takes roughly 15 minutes on a CPU runtime. The labels and light curves are downloaded from NASA by the notebook.

`model_training.py` needs the processed light curves in `data/lightcurves/`. The folder here has all the test stars but only part of the training and validation stars. To get the rest:

```powershell
python src/fetch_lightcurves.py --n-per-class 700 --workers 16
```

## Data sources

* NASA Exoplanet Archive: Kepler Q1-Q17 DR24 TCE table and its `av_training_set` labels
* MAST: Kepler long-cadence light curves
