# Deep Learning Exoplanet Finder

A 1D CNN that scores Kepler transit signals by how likely they are to be planets. CIA 1 project, built from `Exoplanet_Finder_Presentation.pptx`.

## Results (no model was trained or tuned on the test stars)

**Light curves: 210 signals, half of them planet candidates**

| Model | Precision | Recall | F1 | ROC-AUC (95 % interval) | False alarms |
|---|---|---|---|---|---|
| BLS signal strength | 0.615 | 0.941 | 0.744 | 0.671 (0.586 to 0.746) | 60 |
| CNN, slide-5 design | 0.817 | 0.873 | 0.844 | 0.883 (0.834 to 0.929) | 20 |
| Duration ÷ orbit, no training | 0.761 | 0.873 | 0.813 | 0.846 (0.789 to 0.899) | 28 |
| Logistic regression, 11 measurements | 0.807 | 0.941 | 0.869 | 0.926 (0.888 to 0.960) | 23 |
| CNN, dual view | 0.855 | 0.922 | 0.887 | 0.952 (0.921 to 0.978) | 16 |
| **Final model** | **0.841** | **0.931** | **0.884** | **0.964 (0.941 to 0.982)** | **18** |

**BLS is easy to beat here.** Kepler's own search had already found every signal, so the strength of the dip says little about its cause. The simple rows are the fairer test: dividing the dip's duration by the orbit already removes over half of the false alarms, because planets in this data have longer orbits (median 10.4 days, against 1.6 for astrophysical false positives). On these 210 stars the CNN from the proposal is not clearly better than that one number (ROC-AUC gain -0.023 to +0.097), and one dual-view CNN is not clearly better than logistic regression (-0.011 to +0.064). The final model is (+0.038, 95 % interval +0.013 to +0.067), although 18 against 23 false alarms is a small difference.

**The final model** averages five trainings of the dual-view CNN, which judge the *shape* of the dip, with boosted trees, which judge its *measurements*: depth and strength, orbit, duration, steepness, noise, a second dip, and whether odd and even dips differ. The orbit, time and duration of the dip come from NASA's search, for the CNNs too; the rest is measured from the light curve. On the 1,190 training and validation stars, each scored by a version that had not seen it:

| Model | ROC-AUC |
|---|---|
| Slide-5 CNN, one training | 0.915 (0.912 to 0.918 over five trainings) |
| Dual-view CNN, one training | 0.937 (0.934 to 0.941 over five trainings) |
| Five dual-view CNNs, averaged | 0.945 |
| Boosted trees alone | 0.952 |
| **Five CNNs and trees, averaged** | **0.958** |

There the trees add 0.013 to the five CNNs (95 % interval 0.008 to 0.019), and the CNNs add 0.006 to the trees (0.001 to 0.012). On the 210 test stars the gain over the dual-view CNN is +0.012 (-0.006 to +0.033), too small to be sure of, and it raises two more false alarms.

No design or cut-off was chosen on the test stars, but the same 210 stars were scored for every version, so they are not completely fresh: in November, in December, and twice for the final model. In November both CNNs had 14 false alarms, which shows how much one training can differ from the next. The intervals in the first table do not include that.

Why twice for the final model? The first run (ROC-AUC 0.963, 17 false alarms) had a bug: a second dip exactly half an orbit away was cut in two and measured too weak. An automated test found it, not the test result, and the run was repeated with the same design.

At the share of planets in NASA's labelled list (23 %), the final model's precision would be about 62 %, not 84 %, because false positives are more common there. The list leaves out 4,630 signals that NASA marked as unknown.

**Catalogue features (15,737 labelled signals):** ROC-AUC 0.973 for the MLP, 0.973 for XGBoost, 0.970 for Random Forest, 0.940 for Logistic Regression.

**Where the labels come from:** planet candidates and many false positives were judged by NASA's review team, and the rest came from tests such as matching known eclipsing binaries ([Catanzarite 2015](https://exoplanetarchive.ipac.caltech.edu/docs/KSCI-19091-001.pdf), section 6). None of the rules described there uses duration ÷ orbit. One does use planet radius, which the catalogue models read: 135 candidates larger than 25 Earths were relabelled as false positives. Without signals that large, the MLP's ROC-AUC is 0.971 instead of 0.973. Some false positives were found by a poor match to a transit shape, which may make them easier for any model. Shallue & Vanderburg (2018) also found a few wrong labels.

The scores rank candidates for checking. They do not confirm planets.

## Files

| File | What it is |
|---|---|
| `Exoplanet_Finder_Final.ipynb` | The original models in one commented notebook, with its Colab outputs. The final model came later and is in `src/` |
| `model_training.py` | Feature preparation and training of the original models |
| `src/final_model.py`, `src/evidence.py` | The final model: design comparison, training, results, and the measurements it uses |
| `src/fair_checks.py` | The simple rules, the repeated trainings and the short-recording test |
| `app.py`, `.streamlit/config.toml`, `static/` | Streamlit frontend, its colours and its font (Instrument Sans, free licence included) |
| `Exoplanet_Finder_Code.pdf` | Printable listing of the notebook code and `app.py` |
| `Model_Training_Code.pdf` | Printable listing of `model_training.py` |
| `Model_Training_Explained.pdf` | Slide-style explanation of `model_training.py` |
| `screenshots/`, `models/` | Charts and metrics, trained models |
| `data/` | NASA labels, light-curve index, processed light curves |
| `src/` | Light-curve downloader and cleaning, dip search, and the scripts that build the notebook and PDFs |
| `tests/` | Automated tests |

`Exoplanet_Finder.ipynb` and `exoplanet_results/` are the first version from November. Its models were trained without a fixed seed, so its numbers differ (14 false alarms for both CNNs).

## Run the frontend

```powershell
pip install -r requirements.txt
```
```powershell
python -m streamlit run app.py
```

The first start can take up to a minute while TensorFlow loads. After that, pages open in about a second. Restart the app after changing its code.

Only this computer can open the app, because it has no login. To show it on another device on a network you trust, add `--server.address 0.0.0.0` to the command.

| Page | What it shows |
|---|---|
| Candidates | Signals ranked by the final model. Pick one to see its light curve, scores and NASA label |
| Check your data | Type a signal's measurements (scored by the MLP) or upload a light curve as CSV or FITS (cleaned, folded and scored by every light-curve model). **Find the dip for me** searches for the orbit when you don't know it. `data/example_light_curve.csv` is a file to try |
| Results | False alarms, ROC-AUC with intervals, and all metrics |
| How it works | The method, the fairness checks and the limits |

**Why this score** (a tab on the first two pages) shows how much each kind of evidence added for or against a planet. It also colours the points that moved the CNN's answer, found by hiding five neighbouring points at a time and scoring the signal again.

**Shorter recordings score worse.** The results above use about a year of data and NASA's orbit. On the first 70 days or so of the same test stars, the final model finds 78 % of the planet candidates instead of 93 % (ROC-AUC 0.938). If our own dip search also has to find the orbit, ROC-AUC drops to 0.802. The app says so when a recording is short, and warns when there is no clear dip.

**How far to trust the dip search** (`src/find_dip.py`): on 183 test signals with orbits under 20 days, using strips of about 60 days, it found NASA's orbit for 57. Many of the others are too faint for such a short strip. When it reports a clear dip (signal-to-noise ratio of 20 or more, 40 signals), the orbit matched for 28, 4 more were a simple multiple or fraction of it, and 8 were wrong. The app warns when a result is weaker than that.

## Run the tests

```powershell
pip install pytest
```
```powershell
python -m pytest tests -q
```

They check that no star is in two sets, that the saved models reproduce the precision and recall above, that the dip search finds known orbits and is not fooled by a glitch, and that every page opens. They take one to three minutes, mostly TensorFlow starting up.

Tested with Python 3.14. `requirements-tested.txt` lists the exact versions; use it instead of `requirements.txt` if something doesn't work.

## Run the notebook

In Google Colab: upload the notebook, upload `q1_q17_dr24_tce_2026.11.22_04.41.55.csv` in the Files panel, then *Runtime > Run all*. It takes roughly 15 minutes on a CPU runtime. The labels and light curves are downloaded from NASA by the notebook.

`model_training.py` needs the processed light curves in `data/lightcurves/`. The repository has all the test stars but only part of the training and validation stars. The script stops if any are missing. It saves its models in `models/retrained/`, so the published ones that the app uses stay as they are. To download the rest from NASA (about an hour):

```powershell
python src/fetch_lightcurves.py --n-per-class 700 --workers 16
```

## Train the final model

`data/final_model_inputs.npz` holds the prepared inputs of all 1,400 signals, so this works without the light-curve files:

```powershell
python src/final_model.py compare
```
```powershell
python src/final_model.py train
```
```powershell
python src/final_model.py publish
```

`compare` tests the designs without touching the test stars. `train` saves the model and scores the test stars. `publish` updates the numbers the app shows.

The fair comparisons (`repeats` and `short` take several minutes; `short` needs only the test stars):

```powershell
python src/fair_checks.py simple
```
```powershell
python src/fair_checks.py repeats
```
```powershell
python src/fair_checks.py short
```

## Data sources

* NASA Exoplanet Archive: Kepler Q1-Q17 DR24 TCE table and its `av_training_set` labels
* MAST: Kepler long-cadence light curves
