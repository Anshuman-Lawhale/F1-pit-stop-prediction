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

All scores are on held-out **test races** that the models never saw during training or tuning.

**Classification: will the driver pit within the next 3 laps?**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "no pit") | 0.909 | 0.000 | 0.000 | 0.000 | 0.500 |
| KNN | 0.864 | 0.201 | 0.170 | 0.184 | 0.593 |
| KNN + PCA | 0.866 | 0.146 | 0.097 | 0.116 | 0.560 |
| **Decision Tree** | 0.714 | 0.187 | 0.646 | **0.291** | 0.714 |
| Decision Tree + PCA | 0.624 | 0.168 | **0.795** | 0.277 | 0.736 |
| Naive Bayes (Gaussian) | 0.856 | 0.222 | 0.234 | 0.228 | 0.701 |
| **Naive Bayes + PCA** (Gaussian) | 0.678 | 0.179 | 0.713 | 0.287 | **0.740** |

**Regression: how many laps until the next pit stop?**

| Model | MAE (laps) | RMSE | R² |
|---|---|---|---|
| Baseline (mean) | 7.019 | 8.702 | -0.012 |
| **KNN** | **5.986** | **7.841** | **0.178** |
| Decision Tree | 6.527 | 8.879 | -0.053 |
| Ridge | 6.041 | 7.891 | 0.168 |
| KNN + PCA | 6.121 | 7.852 | 0.176 |
| Decision Tree + PCA | 6.218 | 7.947 | 0.156 |
| Ridge + PCA | 6.450 | 8.078 | 0.128 |

### Key findings

- **Accuracy is misleading here.** Always predicting "no pit" scores 90.9% accuracy but never catches a single pit stop, so models were tuned and compared on **F1**.
- **Class-balanced models catch most upcoming stops.** The balanced Decision Tree flags 65% of laps that come right before a stop (F1 0.29), and the PCA version reaches 80% recall, at the cost of more false alarms.
- **Tyre age and race progress drive the predictions.** In the classification tree, tyre life (0.29), race progress (0.22) and laps remaining (0.16) account for about two-thirds of feature importance. Compound and laps remaining lead the regression tree.
- **The best regressor (KNN) predicts the next stop to within about 6 laps on average**, a 15% improvement over the baseline.
- **Decision Trees overfit the regression task.** Training MAE was 5.17 against 6.45 in cross-validation, and test R² fell below zero. Smoother models (KNN, Ridge) generalised better.
- **PCA helped the probabilistic classifiers** (Naive Bayes AUC rose from 0.70 to 0.74) but hurt KNN.

### Limitations

Pit timing also depends on team strategy, undercut/overcut decisions, traffic and tyre allocation, none of which are in lap-timing data. This explains the modest absolute scores (R² ≈ 0.18, precision ≈ 0.2). Natural next steps are gradient-boosted models (XGBoost/LightGBM), gap-to-car-ahead features, and per-circuit tyre degradation estimates.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook F1_Pit_Stop_Prediction.ipynb
```

The notebook expects `f1_strategy_final_dataset.csv` in the same folder. [Add a download link or the script used to build it.]

## Team

Course project, CMP420, American University of Sharjah. Team: Anshuman Lawhale, Aaditya Agarwal, Sidhanth Menon, Zeerak Kamil. My contributions: preprocessing, classification models.
