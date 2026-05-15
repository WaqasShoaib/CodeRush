# =============================================================================
# CodeRush 2026 — Economic Class Classification
# Author: Waqas Shoaib
# Metric: Macro F1 Score  |  Tiebreaker: Middle Class F1
# =============================================================================

import pandas as pd
import numpy as np
import warnings
import json

from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_selection import mutual_info_classif
import xgboost as xgb

warnings.filterwarnings('ignore')
np.random.seed(42)

# =============================================================================
# PATHS — update these to point to your local data files
# =============================================================================
TRAIN_PATH  = 'Coderush-26-ML-Train.csv'
TEST_PATH   = 'Coderush-26-ML-test.csv'
OUTPUT_PATH = 'submission.csv'
MODEL_PATH  = 'best_model_xgb.json'
META_PATH   = 'model_meta.json'

# =============================================================================
# SECTION 1 — DATA LOADING
# =============================================================================
print("SECTION 1: DATA LOADING")

train_raw = pd.read_csv(TRAIN_PATH)
test_raw  = pd.read_csv(TEST_PATH)

print(f"Train shape : {train_raw.shape}")
print(f"Test shape  : {test_raw.shape}")
print(f"Label distribution:\n{train_raw['label'].value_counts()}")


# =============================================================================
# SECTION 2 — DATA CLEANING & PREPROCESSING
# =============================================================================
print("\nSECTION 2: DATA CLEANING & PREPROCESSING")

def preprocess(train, test):
    train, test = train.copy(), test.copy()

    # Drop zero-variance and noise columns
    drop_cols = [
        'interview_mode', 'currency_code', 'survey_year',
        'processing_flag', 'poverty_line_usd',
        'interviewer_id', 'survey_duration_mins'
    ]
    train.drop(columns=drop_cols, inplace=True)
    test.drop(columns=drop_cols,  inplace=True)

    # Log transform + binary flag for heavily skewed capital columns
    for col in ['capital_gain', 'capital_loss', 'net_capital_asset']:
        for df in [train, test]:
            df[col + '_nonzero'] = (df[col] != 0).astype(int)
            df[col + '_log']     = np.log1p(np.abs(df[col]))

    # Derive age from year_of_birth (survey_year = 1994)
    for df in [train, test]:
        df['age'] = 1994 - df['year_of_birth']

    # Drop redundant derived columns
    drop2 = ['is_adult_flag', 'annual_hours_est', 'education', 'year_of_birth']
    train.drop(columns=drop2, inplace=True)
    test.drop(columns=drop2,  inplace=True)

    # Group rare native countries (< 30 occurrences) into 'Other'
    rare = train['native_country'].value_counts()
    rare = rare[rare < 30].index.tolist()
    for df in [train, test]:
        df['native_country'] = df['native_country'].apply(
            lambda x: 'Other' if x in rare else x
        )

    return train, test

train_clean, test_clean = preprocess(train_raw.copy(), test_raw.copy())
print(f"Train after cleaning : {train_clean.shape}")
print(f"Test  after cleaning : {test_clean.shape}")


# =============================================================================
# SECTION 3 — FEATURE ENGINEERING
# =============================================================================
print("\nSECTION 3: FEATURE ENGINEERING")

def engineer_features(train, test):
    train, test = train.copy(), test.copy()

    cat_cols = ['relationship', 'native_country', 'race', 'workclass',
                'occupation', 'sex', 'education_tier', 'marital_status']

    for df in [train, test]:
        df['is_high_occ']    = df['occupation'].isin(
            ['Exec-managerial', 'Prof-specialty', 'Tech-support', 'Protective-serv']
        ).astype(int)
        df['is_married']     = df['marital_status'].isin(
            ['Married-civ-spouse', 'Married-AF-spouse']
        ).astype(int)
        df['is_breadwinner'] = df['relationship'].isin(['Husband', 'Wife']).astype(int)
        df['is_dependent']   = df['relationship'].isin(['Own-child', 'Other-relative']).astype(int)
        df['is_self_emp']    = df['workclass'].isin(['Self-emp-inc', 'Self-emp-not-inc']).astype(int)
        df['is_gov']         = df['workclass'].isin(
            ['Federal-gov', 'Local-gov', 'State-gov']
        ).astype(int)
        df['edu_tier_ord']   = df['education_tier'].map({'Primary': 0, 'Secondary': 1, 'Higher': 2})
        df['capital_power']  = df['capital_gain_log'] - df['capital_loss_log']
        df['overtime_flag']  = (df['hours_per_week'] > 40).astype(int)
        df['undertime_flag'] = (df['hours_per_week'] < 35).astype(int)

    combined         = pd.concat([train.drop(columns=['label'], errors='ignore'), test])
    combined_dummies = pd.get_dummies(combined, columns=cat_cols, drop_first=False)
    train_ohe        = combined_dummies.iloc[:len(train)].copy()
    test_ohe         = combined_dummies.iloc[len(train):].copy()
    train_ohe['label'] = train['label'].values

    print(f"Person-level features after OHE — train: {train_ohe.shape}")
    return train_ohe, test_ohe

train_fe, test_fe = engineer_features(train_clean, test_clean)


# =============================================================================
# SECTION 4 — BAG-LEVEL AGGREGATION (individual → household)
# =============================================================================
print("\nSECTION 4: BAG-LEVEL AGGREGATION")

def aggregate_bags(train_ohe, test_ohe):
    label_map    = {'lower': 0, 'middle': 1, 'upper': 2}
    exclude_cols = ['bag_id', 'bag_size', 'person_idx', 'label']
    num_cols     = [c for c in train_ohe.columns
                    if c not in exclude_cols
                    and train_ohe[c].dtype in ['int64', 'float64', 'bool', 'uint8']]

    agg_dict  = {col: ['mean', 'std', 'max'] for col in num_cols}
    train_bag = train_ohe.groupby('bag_id').agg(agg_dict)
    test_bag  = test_ohe.groupby('bag_id').agg(agg_dict)

    train_bag.columns = ['_'.join(c) for c in train_bag.columns]
    test_bag.columns  = ['_'.join(c) for c in test_bag.columns]

    train_bag['bag_size'] = train_ohe.groupby('bag_id')['bag_size'].first()
    test_bag['bag_size']  = test_ohe.groupby('bag_id')['bag_size'].first()
    train_bag['label']    = train_ohe.groupby('bag_id')['label'].first().map(label_map)

    train_bag.fillna(0, inplace=True)
    test_bag.fillna(0,  inplace=True)
    train_bag.reset_index(inplace=True)
    test_bag.reset_index(inplace=True)

    return train_bag, test_bag

train_bag, test_bag = aggregate_bags(train_fe, test_fe)
print(f"Train bags : {train_bag.shape}")
print(f"Test  bags : {test_bag.shape}")


# =============================================================================
# SECTION 5 — DIMENSIONALITY REDUCTION
# =============================================================================
print("\nSECTION 5: DIMENSIONALITY REDUCTION")

feature_cols = [c for c in train_bag.columns if c not in ['bag_id', 'label']]

# 5.1 Remove near-zero variance features
variances    = train_bag[feature_cols].var()
low_var_cols = variances[variances < 0.001].index.tolist()
train_bag.drop(columns=low_var_cols, inplace=True)
test_bag.drop(columns=[c for c in low_var_cols if c in test_bag.columns], inplace=True)
print(f"Dropped {len(low_var_cols)} near-zero variance features.")

# 5.2 Remove perfect duplicate columns
dup_drops = [
    'net_capital_asset_max', 'net_capital_asset_nonzero_mean',
    'net_capital_asset_nonzero_std', 'net_capital_asset_nonzero_max',
    'capital_power_max', 'sex_Female_mean', 'is_married_max', 'is_married_std',
]
dup_drops = [c for c in dup_drops if c in train_bag.columns]
train_bag.drop(columns=dup_drops, inplace=True)
test_bag.drop(columns=[c for c in dup_drops if c in test_bag.columns], inplace=True)
print(f"Dropped {len(dup_drops)} perfect-duplicate columns.")

# 5.3 Remove low composite-score features (Pearson + Spearman + MI < 0.05)
feature_cols = [c for c in train_bag.columns if c not in ['bag_id', 'label']]
X_all = train_bag[feature_cols].values.astype(float)
y_all = train_bag['label'].values.astype(int)

pearson_s  = {c: abs(stats.pearsonr(train_bag[c], train_bag['label'])[0]) for c in feature_cols}
spearman_s = {c: abs(stats.spearmanr(train_bag[c], train_bag['label'])[0]) for c in feature_cols}
mi_scores  = mutual_info_classif(X_all, y_all, random_state=42, n_neighbors=5)
mi_dict    = dict(zip(feature_cols, mi_scores))

comp = pd.DataFrame({'pearson': pd.Series(pearson_s),
                     'spearman': pd.Series(spearman_s),
                     'mi': pd.Series(mi_dict)})
for col in ['pearson', 'spearman', 'mi']:
    comp[col + '_norm'] = (comp[col] - comp[col].min()) / \
                          (comp[col].max() - comp[col].min() + 1e-9)
comp['composite'] = comp[['pearson_norm', 'spearman_norm', 'mi_norm']].mean(axis=1)

low_score_cols = comp[comp['composite'] < 0.05].index.tolist()
train_bag.drop(columns=low_score_cols, inplace=True)
test_bag.drop(columns=[c for c in low_score_cols if c in test_bag.columns], inplace=True)
print(f"Dropped {len(low_score_cols)} low composite-score features.")

feature_cols = [c for c in train_bag.columns if c not in ['bag_id', 'label']]
X = train_bag[feature_cols].values.astype(float)
y = train_bag['label'].values.astype(int)

print(f"Final feature count : {len(feature_cols)}")
print(f"Class distribution  : {dict(zip(*np.unique(y, return_counts=True)))}")


# =============================================================================
# SECTION 6 — CROSS-VALIDATION: XGBoost + Middle-Class Threshold Optimisation
# =============================================================================
print("\nSECTION 6: XGBoost + THRESHOLD OPTIMISATION (5-fold CV)")

N_FOLDS      = 5
skf          = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
cw_arr       = compute_class_weight('balanced', classes=np.unique(y), y=y)
cw_dict      = dict(zip(np.unique(y), cw_arr))
sample_weights = np.array([cw_dict[yi] for yi in y])

xgb_cv = xgb.XGBClassifier(
    n_estimators     = 500,
    learning_rate    = 0.05,
    max_depth        = 6,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = 'mlogloss',
    random_state     = 42,
    n_jobs           = -1,
    objective        = 'multi:softprob',
    num_class        = 3
)

fold_f1s, fold_mid_f1s, fold_mults = [], [], []
oof_preds = np.zeros(len(y), dtype=int)

for fold, (tr, va) in enumerate(skf.split(X, y)):
    xgb_cv.fit(X[tr], y[tr], sample_weight=sample_weights[tr],
               eval_set=[(X[va], y[va])], verbose=False)
    proba = xgb_cv.predict_proba(X[va])

    # Search best middle-class probability multiplier on this fold's val set
    best_mult, best_f1 = 1.0, 0.0
    for mult in np.arange(1.0, 2.1, 0.05):
        p_adj = proba.copy()
        p_adj[:, 1] *= mult
        f1_t = f1_score(y[va], np.argmax(p_adj, axis=1), average='macro')
        if f1_t > best_f1:
            best_f1, best_mult = f1_t, mult

    p_final = proba.copy()
    p_final[:, 1] *= best_mult
    preds = np.argmax(p_final, axis=1)
    oof_preds[va] = preds
    fold_mults.append(best_mult)

    f1     = f1_score(y[va], preds, average='macro')
    mid_f1 = f1_score(y[va], preds, average=None, labels=[0, 1, 2])[1]
    fold_f1s.append(f1)
    fold_mid_f1s.append(mid_f1)
    print(f"  Fold {fold+1}: Macro F1 = {f1:.4f}  |  Middle F1 = {mid_f1:.4f}  |  mult = {best_mult:.2f}")

CV_F1   = np.mean(fold_f1s)
CV_MID  = np.mean(fold_mid_f1s)
AVG_MULT = np.mean(fold_mults)

print(f"\nMean Macro F1  : {CV_F1:.4f} ± {np.std(fold_f1s):.4f}")
print(f"Mean Middle F1 : {CV_MID:.4f} ± {np.std(fold_mid_f1s):.4f}")
print(f"Avg multiplier : {AVG_MULT:.2f}")
print("\nFull OOF Report:")
print(classification_report(y, oof_preds, target_names=['lower', 'middle', 'upper']))


# =============================================================================
# SECTION 7 — TRAIN ON FULL DATA & GENERATE SUBMISSION
# =============================================================================
print("\nSECTION 7: TRAIN ON FULL DATA & GENERATE SUBMISSION")

xgb_final = xgb.XGBClassifier(
    n_estimators     = 500,
    learning_rate    = 0.05,
    max_depth        = 6,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = 'mlogloss',
    random_state     = 42,
    n_jobs           = -1,
    objective        = 'multi:softprob',
    num_class        = 3
)
xgb_final.fit(X, y, sample_weight=sample_weights, verbose=False)

X_test         = test_bag[feature_cols].values.astype(float)
test_proba     = xgb_final.predict_proba(X_test)
test_proba_adj = test_proba.copy()
test_proba_adj[:, 1] *= AVG_MULT
test_preds     = np.argmax(test_proba_adj, axis=1)

print(f"Test predictions — 0(lower):{(test_preds==0).sum()}, "
      f"1(middle):{(test_preds==1).sum()}, 2(upper):{(test_preds==2).sum()}")

submission = pd.DataFrame({'bag_id': test_bag['bag_id'].values, 'label': test_preds})
submission.to_csv(OUTPUT_PATH, index=False)
print(f"Saved: {OUTPUT_PATH}")


# =============================================================================
# SECTION 8 — SAVE MODEL FILES
# =============================================================================
print("\nSECTION 8: SAVE MODEL FILES")

xgb_final.save_model(MODEL_PATH)
print(f"Saved: {MODEL_PATH}")

model_meta = {
    'feature_cols'     : feature_cols,
    'avg_multiplier'   : float(AVG_MULT),
    'fold_multipliers' : [float(m) for m in fold_mults],
    'cv_macro_f1'      : float(CV_F1),
    'cv_middle_f1'     : float(CV_MID),
    'n_features'       : len(feature_cols)
}
with open(META_PATH, 'w') as f:
    json.dump(model_meta, f, indent=2)
print(f"Saved: {META_PATH}")

print("\nDone.")
