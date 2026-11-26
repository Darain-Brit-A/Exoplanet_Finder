# Deep Learning Exoplanet Finder

Code for the CIA 1 project described in `Exoplanet_Finder_Presentation.pptx`.

## Files

| File | What it does | Slide |
|---|---|---|
| `src/data_utils.py` | Loads the TCE CSV, joins DR24 labels (PC = 1, AFP/NTP = 0, UNK dropped), feature prep | 4 |
| `src/fetch_lightcurves.py` | Downloads real Kepler light curves from MAST; removes outliers, flattens, normalises, builds global (201) and local (61) views; computes the BLS baseline SNR | 6, 7 |
| `src/build_notebook.py` | Generates `Exoplanet_Finder.ipynb` | – |
| `Exoplanet_Finder.ipynb` | EDA, star-level split, MLP + LogReg/RF/XGBoost on catalogue features, slide-5 1D CNN, dual-view CNN, CNN vs BLS, ranked candidates. Saves every plot to `screenshots/` | 3–9 |
| `app.py` | Streamlit demo: inspect a signal, ranked list, catalogue scorer, metrics | 9 |
| `data/dr24_labels.csv` | Labels (`av_training_set`) from the NASA Exoplanet Archive | 4 |

## How to run

```powershell
pip install -r requirements.txt
```

1. Labels are already in `data/`. To re-download them:
```powershell
curl.exe --ssl-no-revoke -L "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid,tce_plnt_num,av_training_set,av_pred_class+from+q1_q17_dr24_tce&format=csv" -o data/dr24_labels.csv
```
2. Download and preprocess the light curves. This takes about 40 min, and it resumes: finished stars are skipped.
```powershell
python src/fetch_lightcurves.py --n-per-class 700 --workers 16
```
3. Open and run the notebook. Plots and metric CSVs are written to `screenshots/` and models to `models/`.
```powershell
python -m jupyter lab Exoplanet_Finder.ipynb
```
4. Launch the demo app. It needs the models from step 3.
```powershell
python -m streamlit run app.py
```

## Notes
* All splits are **by star** (`kepid`), so no star appears in both train and test.
* Class imbalance is handled with class weights. We report Precision, Recall, F1, ROC-AUC and PR-AUC.
* Downloads call `curl --ssl-no-revoke` because Python's SSL check is intercepted on this machine.
* The model scores support candidate screening. They do not confirm planets.
