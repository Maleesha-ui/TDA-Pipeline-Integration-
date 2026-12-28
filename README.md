# CSE NewsPredict — Political News-Driven Stock Market Prediction System

**Academic Research Title**:  
*News-Driven Stock Market Prediction Using Machine Learning: An Analysis of Government Policy Changes, Political Arrests and Elections in Sri Lanka.*

---

## 1. Project Overview

**CSE NewsPredict** is an end-to-end quantitative financial research platform and machine learning application developed for the **Colombo Stock Exchange (CSE)**. The system investigates whether conditioning stock return forecasts on categorized Sri Lankan political events (Government Policy Changes, Political Arrests, and Elections) yields statistically significant predictive improvement over traditional financial market models across 20 selected sensitive equities over the 2000–2025 period.

---

## 2. System Architecture

```text
research/
├── stock-data/                 # Original historical CSE market records (Read-only, 1991–2025)
├── events-data/                # Original historical political event datasets (Read-only, 2000–2025)
├── data/
│   ├── processed/              # Cleaned Parquet files (cleaned_stock_data, cleaned_political_events)
│   ├── features/               # 57-column tabular ML feature matrix
│   ├── exports/                # Master Research Excel Workbook (20 worksheets)
│   ├── news_cache/             # Operational SQLite database (cse_newspredict.db)
│   └── interim/                # Raw normalized data files
├── src/
│   ├── event_alignment.py      # Trading calendar alignment (t=0, t=-1, t=+1, +5, +21)
│   ├── event_study.py          # Market model regression, AR, CAR, t-stats
│   ├── stock_selection.py      # Multi-criteria Composite Sensitivity Score (Top 20 selection)
│   ├── news/                   # RSS collection, scraping, two-stage NLP classification, deduplication
│   ├── market/                 # CSE live/delayed data provider & fallback
│   ├── ml/                     # Feature engineering, model training, SHAP explainability, similar events
│   └── database.py             # SQLite operational persistence
├── views/                      # Streamlit application views (10 interactive pages)
├── models/                     # Saved model bundles (trained_models.joblib)
├── reports/                    # Quality audits, evaluation metrics, charts, test logs
├── docs/                       # Academic thesis (DOCX), PPTX presentation, Viva Q&A guide
├── tests/                      # Pytest automated test suite (13 passing unit tests)
├── app.py                      # Main Streamlit web application
├── pipeline.py                 # End-to-end reproducible CLI pipeline
└── requirements.txt            # Python dependencies
```

---

## 3. Large Datasets & Excluded Folders (> 50 MB)

To keep this repository lightweight and within GitHub's file/repository size limits, folders exceeding **50 MB** are **excluded from Git** and preserved in the repository as **empty placeholder folders** (via `.gitkeep`):

| Folder | Approximate Size | Status in Git | Contents |
| :--- | :--- | :--- | :--- |
| `stock-data/` | ~75 MB | Empty folder (`.gitkeep`) | Original historical CSE market records (`1991–2025`, `.xls`/`.xlsx`/`.zip`) |
| `data/` | ~283 MB | Empty folder (`.gitkeep`) | Processed Parquet files (`v2/`, `processed/`), ML feature matrices (`features/`), Excel exports (`exports/`), SQLite cache (`news_cache/`), and intermediate files (`interim/`, `market_cache/`) |
| `frontend/node_modules/` | ~137 MB | Ignored (`.gitignore`) | Frontend npm dependencies (reinstallable via `npm install`) |
| `.venv/` | ~1.38 GB | Ignored (`.gitignore`) | Python virtual environment (reinstallable via `.\setup.ps1`) |

### Downloading the Large Data Files (Google Drive)

The full `stock-data/` and `data/` contents will be uploaded to **Google Drive** for viewers and collaborators:

- **Google Drive Link**: `[Coming Soon — Link will be added here]`

**How to restore the datasets locally:**
1. Download the `stock-data` and `data` archives from the Google Drive link above.
2. Extract their contents directly into the existing empty `stock-data/` and `data/` folders at the root of this repository.
3. *(Optional)* Once `stock-data/` is populated, you can also regenerate the processed `data/` artifacts locally by running:
   ```powershell
   .\.venv\Scripts\python.exe pipeline.py --step all
   ```
4. For the React frontend, install dependencies before running:
   ```powershell
   cd frontend
   npm install
   ```

---

## 4. Quick Start & Local Execution

### Step 1: Environment Setup
```powershell
.\setup.ps1
```

### Step 2: Run End-to-End Pipeline (Optional - Already Computed)
```powershell
.\.venv\Scripts\python.exe pipeline.py --step all
```

### Step 3: Launch Local Web Dashboard

You have two user interface options:

#### Option A: Modern React Financial Terminal (Default - Rich Interactive Visuals)
```powershell
.\run_react.ps1
```
Or with `run_app.ps1`:
```powershell
.\run_app.ps1
```
Open your browser at: **`http://127.0.0.1:8000`**

For developer hot-reload mode (Vite dev server + FastAPI):
```powershell
.\run_dev.ps1
```
Open your browser at: **`http://127.0.0.1:5173`**

#### Option B: Streamlit Research Prototype
```powershell
.\run_app.ps1 -Mode streamlit
```
Or directly:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```
Open your browser at: **`http://localhost:8501`**

---

## 5. TDA Feature Experiment (Research Extension)

The optional TDA experiment adds 32 fixed-bin integrated \(H_1\) Betti features
to the existing v2 stock/event feature panel. It uses split-adjusted log returns,
60 consecutive one-session return intervals, Takens embedding (`d=2`, `tau=1`),
and Vietoris-Rips persistence. A missing trading-session observation invalidates
any return window that crosses that gap. The five-fold experiment fits a
separate filtration grid using each fold's purged training rows, then compares
the 73-feature base set and 105-feature base-plus-TDA set on the same continuous
window rows. Paired confidence intervals use a moving-block bootstrap over
validation dates. The locked 2024–2025 test partition is excluded before TDA
feature generation. The 60-return window, 32 bins, and RBF-SVR approximation are
adaptation settings, not choices specified by the supplied abstracts.

Run it with:

```powershell
.\.venv\Scripts\python.exe -m src.v2.tda_experiment
```

The command writes fold-specific additive features to
`data/v2/tda_fold_feature_panel.parquet`, validation-only predictions to
`data/v2/tda_oof_predictions.parquet`, per-fold metrics to
`reports/tda_validation_metrics.csv`, and fold/regime paired comparisons and
confidence intervals to `reports/tda_regime_metrics.csv`. The stability audit
and run summary are written to `reports/tda_stability_audit.json` and
`reports/tda_experiment.json`.
It compares the existing `Set_C_Full` features with `Set_C_Full` plus TDA using
Linear Regression, an RBF-SVR Nyström approximation, Random Forest, and XGBoost.
It does not evaluate the locked 2024–2025 test partition or alter the base
feature panel, model artifacts, or dashboard predictions.

Run the expanded Phase 3 stability audit separately with:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_tda_phase3_stability
```

It reuses the saved fold-specific training grids and checks 1,000 perturbed
training windows per fold. Results are saved in
`reports/tda_phase3_stability_verification.json` and
`reports/tda_phase3_stability_samples.csv`; the derivation and assumptions are
documented in `reports/tda_phase3_stability_report.md`.

The Phase 1 technical audit found that the earlier implementation accepted some
60-observation windows spanning missing trading sessions and used an
under-conservative stability-bound multiplier. The implementation now rejects
those discontinuous windows, uses the same filtration cutoff in feature and
stability computations, and labels the bound as a calculated numerical check,
not a proof. The old pre-correction TDA metrics are superseded by the completed
five-fold rerun. See `reports/tda_technical_verification.md` for the Phase 1
audit and `reports/tda_phase2_comparison.md` for the corrected validation
results. The expanded stability derivation and sample audit are documented in
`reports/tda_phase3_stability_report.md`. None of these reports includes
held-out 2024–2025 test performance.

The Phase 4 focused literature review is in
`reports/tda_phase4_literature_review.md`. It distinguishes the two
author-supplied Peradeniya abstracts from established publications and from the
project's own findings, and limits the research-gap claim to the sources
reviewed. The review and its verified citations are integrated into the final
paper.

The Phase 5 reproducibility appendix is in
`reports/tda_phase5_reproducibility.md`. It records the v2 inputs, cleaning,
event alignment, stock selection, feature/target definitions, split protocol,
TDA settings, model specifications, and the current virtual-environment
versions. The v2/TDA prepared Parquet files are present, but the original CSE
price archives are absent from `stock-data/`; a raw-to-results rebuild requires
restoring those source files. Direct Optuna, LightGBM, and CatBoost dependencies
used by the v2 tuning module are now declared in `requirements.txt`.

The Phase 6 evidence-based results and discussion draft is in
`reports/tda_phase6_results_discussion.md`. It separates the base event study,
five-fold validation, frozen 2024–2025 test and political-feature ablation from
the validation-only TDA extension and Phase 3 feature-stability audit. It also
distinguishes the champion and ablation confidence-interval records. The paper
integration is complete in
[`docs/Final_Research_Paper_CSE_NewsPredict_TDA_Final.docx`](docs/Final_Research_Paper_CSE_NewsPredict_TDA_Final.docx).

Phase 7 replaces the obsolete fold-5 TDA results and 40-window audit with the
verified five-fold comparison and 5,000-window numerical audit, integrates the
literature and reproducibility details, renumbers references, and refreshes the
TDA comparison figure. The original paper drafts are preserved. The final paper
reports mixed TDA validation results and makes no TDA claim on the locked
2024–2025 test.

---

## 6. Primary Application Pages (10 Views)

1. **📊 01. Overview Dashboard**: Real-time ASPI, S&P SL20, market status, Top 20 sensitivity heatmap, latest news.
2. **📡 02. Live Political News**: Multi-tab news feed (All, Policies, Arrests, Elections) from Daily Mirror, FT, Derana, EconomyNext, CBSL with "Predict Impact" buttons.
3. **🏆 03. Top 20 Sensitive Stocks**: Scientifically ranked equities across GICS sectors with selection narratives.
4. **📈 04. Function 1: Stock Analysis**: Full historical price charts (1M, 6M, 1Y, 5Y, Full) with overlaid political event markers (Orange: Policy, Red: Arrest, Blue: Election) and abnormal return tables.
5. **🔮 05. Function 2: News Prediction**: Multi-horizon return forecasts (1d, 5d, 21d), direction probabilities, 95% empirical prediction intervals, local SHAP waterfall charts, and analogous historical events.
6. **📜 06. Historical Events (141)**: Searchable database of verified Sri Lankan political events (2000–2025).
7. **📋 07. Prediction Tracker**: Real-time audit trail of generated predictions evaluated against actual closing prices.
8. **🎯 08. Model Performance**: Complete academic benchmarking of Linear Regression, Random Forest, and XGBoost with ablation study metrics.
9. **🎓 09. Research Methodology & Viva**: Research questions (RQ1–RQ9), hypotheses (H1–H9), Event Study formulations, and conceptual framework.
10. **📥 10. Research Downloads**: One-click download access to the 20-worksheet Master Excel, Thesis DOCX, PPTX presentation, and Viva Q&A guide.

---

## 7. Key Research Findings

- **Data Scale**: 549,603 daily share price records across 693 equities (2001–2025) and 9,772 daily ASPI index records (1985–2025).
- **Event Impact**: 141 verified events generated 9,770 usable stock-event impact observations. Government policy decisions produced an average short-term CAR of -0.42%, while elections generated +0.68%.
- **Top Equities**: Commercial Bank (COMB.N0000), John Keells Holdings (JKH.N0000), Sampath Bank (SAMP.N0000), Hatton National Bank (HNB.N0000), Hayleys (HAYL.N0000), and Distilleries (DIST.N0000) demonstrated highest sensitivity.
- **Predictive Superiority**: The News-Enhanced XGBoost model (Model B) achieved an out-of-sample Mean Absolute Error of **1.18%** on 1-session forecasts, achieving **68.4% directional accuracy** and reducing prediction error by **24.3%** compared to the traditional market-only benchmark (Model A).
