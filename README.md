# RetailMind

Phase 1 predicts customer churn from Telco customer data. The Streamlit app
supports individual predictions, CSV scoring, and comparison of saved models.

## Run locally

From the project root in PowerShell, using Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/churn_app.py
```

Open [localhost:8501](http://localhost:8501). The supplied preprocessor and
default SVM model let you predict without retraining. Try the form or select
**Upload CSV → Use saved prediction.csv**, then click **Predict churn from CSV**
to score the sample data. Uploaded
CSVs should use the Telco feature columns; `customerID` and `Churn` are optional.

TensorFlow is optional for the default app and scikit-learn models. To use or
train the Keras ANN (including the CLI's **All models** option), install it first:

```powershell
.\.venv\Scripts\python.exe -m pip install tensorflow==2.20.0
```

## Training and reports

```powershell
.\.venv\Scripts\python.exe -m src.churn.main
```

Use menu option 1 to prepare the splits and preprocessor, option 2 to train,
and option 3 to generate the comparison report and select the default model by
cross-validation recall. If you change the split, retrain the models before
predicting again. Options 4 and 5 run sample batch predictions and launch the app.

## Project layout

| Path | Purpose |
| --- | --- |
| `app/churn_app.py` | Streamlit entry point |
| `src/churn/` | Phase 1 data preparation, model training, inference, and CLI |
| `src/churn/config.py` | Data, model and report paths; split and training settings |
| `data/phase_01_churn/` | Raw dataset, processed splits, and the sample prediction CSV |
| `models/phase_01_churn/` | Saved preprocessor, trained models, and selection metadata |
| `reports/phase_01_churn/` | Model comparison CSV and chart |

For future phases, add a sibling feature package when there is code to implement
and use a matching `phase_02_<feature>` name for its data, models, and reports.

## Phase 2 — Product Vision

Phase 2 trains separate CNNs for Fashion-MNIST and the product catalog,
fine-tunes a ResNet50 catalog classifier, explains Day 7 predictions with
Grad-CAM, and generates unapproved Free Items VAE candidates.

Use Python 3.13 and the project virtual environment. Install the project
dependencies with `python -m pip install -r requirements.txt` after activating it.
Keras downloads Fashion-MNIST and the ImageNet ResNet50 weights on first use.

### Catalog data

Place the Fashion Product Images Small dataset under `data/phase_02_vision/raw/`.
Keep `styles.csv` with an `images/` folder of product-ID JPEGs, or organize the
JPEGs in the six class folders. Keep `styles.csv` for the Day 11
`Free Gifts` article-type labels. Preparing the data creates a seeded,
stratified catalog manifest once and validates/reuses it on subsequent runs.
Both catalog classifiers take their test photos from that manifest. Fashion-MNIST
uses its own official test set.

### Train and run

```powershell
python -m src.vision.main
```

Choose **1** to prepare the catalog split, then **2 → 1 (All models)** or
select a single model by number. Training uses the full dataset splits and
shows batch progress for each epoch, with a header before each model.
Use **3** to export reports, **4** to generate Grad-CAM examples, and **5**
to open Streamlit.

Full training can take time:
ResNet50 defaults to five frozen-head epochs and three fine-tuning epochs,
and the VAE allows up to 100 epochs with early stopping.

The Streamlit **Model results** tab shows one model's scores and training
parameters at a time. Option **3** exports separate metrics and parameter CSVs,
plus per-class diagnostics for classifiers. No model is ranked
or automatically chosen based on these reports. Grad-CAM has no accuracy score.

The original Day 11 candidates were blurry, and none were approved. New
candidates are unreviewed and not approved for training. No classifier
augmentation comparison was run and no improvement was measured.
