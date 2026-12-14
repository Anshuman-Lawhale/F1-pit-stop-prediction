# F1 Pit Stop Prediction

Predicting **when a Formula 1 driver will pit**, using lap-by-lap race data from the 2021–2024 seasons.

The project frames pit strategy as two machine-learning problems:

| Task | Target | Question |
|---|---|---|
| Classification | `PitSoon` | Will the driver pit within the next 3 laps? |
| Regression | `LapsUntilNextPit` | How many laps until the driver's next pit stop? |

## Data

- **Source:** [e.g. FastF1 timing data, 2021–2024]
- **Size:** 80,158 laps from 74 races after cleaning
- **Class balance:** only 3.1% of laps are pit laps, and 8.7% are "pit within 3 laps", so the classification task is heavily imbalanced
- **Features:** lap number, tyre compound and age, fresh-tyre flag, grid position, safety car / VSC / DRS flags, rainfall, race progress and laps remaining (plus lap/sector times and weather for regression)

## Method

**Preprocessing**
- Forward/back-filled tyre data within each stint; interpolated missing sector times
- Flagged out-laps and pit-lane starts
- Detected lap-time outliers per race with an iterative robust regression on tyre compound, tyre age and lap number
- Built race-relative lap times and race-progress features

**Avoiding data leakage**
- Train/test split **by race** (`GroupShuffleSplit`), so laps from the same race never appear in both sets
- Race-grouped 5-fold cross-validation (`StratifiedGroupKFold` / `GroupKFold`)
- Scaling and PCA fitted inside pipelines, on training folds only
- Race-relative lap times excluded from classification, since they use information from later laps

**Models** (each tuned with `GridSearchCV`, with and without PCA)
- Classification: KNN, Decision Tree, Naive Bayes (Gaussian / Bernoulli / Multinomial), against a majority-class baseline
- Regression: KNN, Decision Tree, Ridge, against a mean-prediction baseline

## Results

**Classification (test races)**

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Baseline (always "no pit") | – | – | – | 0.50 |
| KNN | [ ] | [ ] | [ ] | [ ] |
| Decision Tree | [ ] | [ ] | [ ] | [ ] |
| Naive Bayes | [ ] | [ ] | [ ] | [ ] |

**Regression (test races)**

| Model | MAE (laps) | RMSE | R² |
|---|---|---|---|
| Baseline (mean) | [ ] | [ ] | [ ] |
| KNN | [ ] | [ ] | [ ] |
| Decision Tree | [ ] | [ ] | [ ] |
| Ridge | [ ] | [ ] | [ ] |

**Key findings:** [e.g. tyre age and race progress were the most important features; the best model predicted the next stop within X laps on average]

## How to run

```bash
pip install -r requirements.txt
jupyter notebook F1_Pit_Stop_Prediction.ipynb
```

The notebook expects `f1_strategy_final_dataset.csv` in the same folder. [Add a download link or the script used to build it.]

## Team

Course project, [course code], American University of Sharjah. Team: Anshuman Lawhale, [teammates]. My contributions: [e.g. preprocessing, classification models].
