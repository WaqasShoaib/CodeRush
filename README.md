# CodeRush 2026 — Economic Class Classification

**Competition:** CodeRush 2026 ML Module  
**Task:** Classify households (bags of individuals) into `lower`, `middle`, or `upper` economic class  
**Metric:** Macro F1 Score (tiebreaker: Middle Class F1)  
**Author:** Waqas Shoaib

---

## Approach

This is a **Multiple Instance Learning (MIL)** problem — each sample is a household (bag) containing multiple individuals (instances), and a single label is assigned per household.

### Pipeline

1. **Preprocessing** — Drop zero-variance/noise columns, log-transform skewed capital features, derive `age` from `year_of_birth`, group rare native countries
2. **Feature Engineering** — Binary domain flags (occupation tier, marital status, work type), ordinal education encoding, capital power score, work-hours flags, one-hot encoding of categoricals
3. **Bag Aggregation** — Aggregate individual-level features to household level using `mean`, `std`, and `max` statistics
4. **Dimensionality Reduction** — Remove near-zero variance features, drop perfect-duplicate columns, filter by composite relevance score (Pearson + Spearman + Mutual Information)
5. **Modeling** — XGBoost (`multi:softprob`) with 5-fold stratified CV and class-weight balancing
6. **Threshold Optimisation** — Per-fold search for the best middle-class probability multiplier to directly maximise the tiebreaker metric (Middle Class F1)

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
lightgbm
scipy
```

Install with:

```bash
pip install pandas numpy scikit-learn xgboost lightgbm scipy
```

---

## Usage

1. Place the data files in the same directory as `solution.py` (or update the paths at the top of the file):
   - `Coderush-26-ML-Train.csv`
   - `Coderush-26-ML-test.csv`

2. Run:

```bash
python solution.py
```

3. Outputs:
   - `submission.csv` — predictions for the test set
   - `best_model_xgb.json` — trained XGBoost model
   - `model_meta.json` — feature list, CV scores, and threshold multipliers

---

## Results (5-fold CV)

| Metric        | Score  |
|---------------|--------|
| Macro F1      | see terminal output |
| Middle F1     | see terminal output |
