# Bangkok Crime Risk ML — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Jupyter notebook ML project that finds the relationship between Bangkok district demographics (birth/death/migration rates, population density) and area crime riskiness, using weighted risk score regression (Part b) and per-AGroup multi-output regression (Part c).

**Architecture:** All three CSV datasets are joined at Bangkok district level (~50 districts). Crime spot data is aggregated from individual spots to district-level counts and a weighted risk score. Two regression approaches are used: Ridge (primary, interpretable at small n) and Random Forest (comparison), both evaluated with Leave-One-Out CV.

**Tech Stack:** Python, pandas, numpy, scikit-learn 1.8, matplotlib 3.10, seaborn 0.13. Notebook: `main.ipynb`. Font: `Tahoma` (Windows, supports Thai).

**Design spec:** `docs/superpowers/specs/2026-04-23-bangkok-crime-risk-ml-design.md`

---

## File Structure

| File | Action | Purpose |
|------|--------|---------|
| `main.ipynb` | Modify | Add all new cells after existing cell `22f03e1b` |

All implementation is in `main.ipynb`. Each code cell is preceded by a markdown cell. The approach decision is documented in a dedicated markdown cell before the modeling section.

---

## Data Notes (read before implementing)

- **Join keys:** `risky_area['AreaDist']` = `area_pop_dense['เขต']` = `pop_change['สำนักงานเขต']` (after stripping whitespace)
- **`pop_change` cleanup needed:** strip trailing spaces from `สำนักงานเขต`; filter out the `'รวมยอด'` grand-total row
- **`risky_area`** and **`area_pop_dense`** district names match exactly (verified)
- **`pop_change`** numeric columns are already `int64` — no string parsing needed
- **`area_pop_dense`** population column (`'ประชากร (คน)'`) is `int64`, density is `float64`

---

## AGroup Weights (agreed with user)

```python
AGROUP_WEIGHTS = {
    'แหล่งมั่วสุม': 5,
    'จุดล่อแหลมต่อการเกิดอาชญากรรม': 5,
    'จุดมืด จุดเปลี่ยว': 4,
    'จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ': 4,
    'ประชากรหนาแน่น/พลุกพล่าน': 3,
    'โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม': 2,
    'จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ': 1,
}
```

---

## Task 1: Project Introduction Markdown Cell

**Files:**
- Modify: `main.ipynb` (insert markdown cell before cell `3d8415e3`)

- [ ] **Step 1: Add project intro markdown cell**

Insert a markdown cell **before** cell `3d8415e3` with this content:

```markdown
# Bangkok Crime Risk — ML Analysis

## Project Overview

This notebook investigates how district-level demographic factors in Bangkok — birth rate, death rate, migration rates, and population density — relate to the **riskiness** of areas, as catalogued in the BKK crime-rate dataset.

### Data Sources
| Dataset | Description | Level |
|---------|-------------|-------|
| `bkk-crimerate.csv` | 627 individual risk spots across Bangkok | Spot-level |
| `pop_dense.csv` | Population and density per district | District-level |
| `birth_death_migrate.csv` | Births, deaths, migration per district | District-level |

All three datasets are joined at **district level** (~50 Bangkok districts).

### Analysis Structure
- **Part b:** Predict a weighted risk score per district (Ridge + Random Forest, LOO-CV)
- **Part c:** Predict count of each risk area type (AGroup) per district (Multi-output Ridge)
```

---

## Task 2: Data Cleanup and Feature Engineering

**Files:**
- Modify: `main.ipynb` (append cells after `22f03e1b`)

- [ ] **Step 1: Add markdown cell explaining data cleaning**

Insert a markdown cell after cell `22f03e1b`:

```markdown
## Data Cleaning & Feature Engineering

We clean district names in the birth/death/migration dataset (trailing spaces, total row) and compute per-capita demographic rates per district:

- **birth_rate** = (births_male + births_female) / population
- **death_rate** = (deaths_male + deaths_female) / population
- **migration_in_rate** = (in_male + in_female) / population
- **migration_out_rate** = (out_male + out_female) / population
- **net_migration_rate** = migration_in_rate − migration_out_rate
- **pop_density** — already provided in pop_dense.csv (people per km²)

All rates are per-person (not per 10k) at this stage; the risk score normalization happens separately.
```

- [ ] **Step 2: Add feature engineering code cell**

Insert a code cell immediately after the markdown from Step 1:

```python
import matplotlib
matplotlib.rcParams['font.family'] = 'Tahoma'  # Windows font with Thai support
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Clean pop_dense ---
pop = area_pop_dense.rename(columns={
    'เขต': 'district',
    'ประชากร (คน)': 'population',
    'พื้นที่ (ตร.กม.)': 'area_km2',
    'ความหนาแน่นของประชากรต่อพื้นที่': 'pop_density',
})

# --- Clean birth/death/migration ---
birth = pop_change.copy()
birth['district'] = birth['สำนักงานเขต'].str.strip()
birth = birth[~birth['district'].str.startswith('รวมยอด')].copy()
birth = birth.rename(columns={
    'การเกิด (Births)_ชาย (Male)': 'births_m',
    'การเกิด (Births)_หญิง (Female)': 'births_f',
    'การตาย (Deaths)_ชาย (Male)': 'deaths_m',
    'การตาย (Deaths)_หญิง (Female)': 'deaths_f',
    'การย้ายเข้า (Registered-in)_ชาย (Male)': 'mig_in_m',
    'การย้ายเข้า (Registered-in)_หญิง (Female)': 'mig_in_f',
    'การย้ายออก (Registered-out)_ชาย (Male)': 'mig_out_m',
    'การย้ายออก (Registered-out)_หญิง (Female)': 'mig_out_f',
})

# --- Merge and compute rates ---
demo = pop.merge(
    birth[['district', 'births_m', 'births_f', 'deaths_m', 'deaths_f',
           'mig_in_m', 'mig_in_f', 'mig_out_m', 'mig_out_f']],
    on='district'
)
demo['birth_rate']         = (demo['births_m'] + demo['births_f']) / demo['population']
demo['death_rate']         = (demo['deaths_m'] + demo['deaths_f']) / demo['population']
demo['migration_in_rate']  = (demo['mig_in_m'] + demo['mig_in_f']) / demo['population']
demo['migration_out_rate'] = (demo['mig_out_m'] + demo['mig_out_f']) / demo['population']
demo['net_migration_rate'] = demo['migration_in_rate'] - demo['migration_out_rate']

FEATURES = ['pop_density', 'birth_rate', 'death_rate',
            'migration_in_rate', 'migration_out_rate', 'net_migration_rate']

print(f"Demographics table: {demo.shape[0]} districts")
demo[['district', 'population', 'pop_density', 'birth_rate', 'death_rate', 'net_migration_rate']].head(5)
```

- [ ] **Step 3: Verify output**

Expected: table with 50 rows, no NaN in feature columns. Run cell and confirm.

---

## Task 3: Risk Score Computation (Part b Target)

**Files:**
- Modify: `main.ipynb` (append after Task 2 cells)

- [ ] **Step 1: Add markdown cell**

```markdown
## Part b — Weighted Risk Score (Target Variable)

Each of the 7 AGroup categories is assigned a severity weight (agreed with domain knowledge):

| Weight | AGroup | Meaning |
|--------|--------|---------|
| 5 | แหล่งมั่วสุม | Loitering / hangout spots |
| 5 | จุดล่อแหลมต่อการเกิดอาชญากรรม | Crime-prone spots |
| 4 | จุดมืด จุดเปลี่ยว | Dark / isolated spots |
| 4 | จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ | Abandoned / illegal dumping |
| 3 | ประชากรหนาแน่น/พลุกพล่าน | Densely crowded areas |
| 2 | โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม | Damaged structure |
| 1 | จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ | Area being fixed |

The district risk score is the **sum of (spot_count × weight)** for all spots in the district, then **normalized per 10,000 residents** to remove district-size bias.
```

- [ ] **Step 2: Add risk score code cell**

```python
AGROUP_WEIGHTS = {
    'แหล่งมั่วสุม': 5,
    'จุดล่อแหลมต่อการเกิดอาชญากรรม': 5,
    'จุดมืด จุดเปลี่ยว': 4,
    'จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ': 4,
    'ประชากรหนาแน่น/พลุกพล่าน': 3,
    'โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม': 2,
    'จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ': 1,
}

risky_area['agroup_weight'] = risky_area['AGroup'].map(AGROUP_WEIGHTS)

district_risk = (
    risky_area
    .groupby('AreaDist')
    .agg(raw_risk_score=('agroup_weight', 'sum'), spot_count=('id', 'count'))
    .reset_index()
    .rename(columns={'AreaDist': 'district'})
)

district_risk = district_risk.merge(demo[['district', 'population']], on='district')
district_risk['risk_score_per_10k'] = (
    district_risk['raw_risk_score'] / district_risk['population'] * 10_000
)

TARGET_B = 'risk_score_per_10k'

print(f"Districts with risk data: {len(district_risk)}")
district_risk[['district', 'spot_count', 'raw_risk_score', 'risk_score_per_10k']]\
    .sort_values('risk_score_per_10k', ascending=False).head(10)
```

- [ ] **Step 3: Add master dataset merge code cell (with preceding markdown)**

Markdown:
```markdown
### Master Dataset

Combine all features and the target into a single district-level DataFrame.
```

Code:
```python
df = demo[['district', 'population'] + FEATURES].merge(
    district_risk[['district', TARGET_B, 'spot_count']],
    on='district'
)

print(f"Master dataset shape: {df.shape}  (districts × columns)")
df[FEATURES + [TARGET_B]].describe().round(4)
```

- [ ] **Step 4: Verify**

Expected: 50 rows, 9+ columns, no NaN. Confirm by running both cells.

---

## Task 4: Exploratory Data Analysis

**Files:**
- Modify: `main.ipynb` (append after Task 3 cells)

- [ ] **Step 1: Add EDA intro markdown**

```markdown
## Exploratory Data Analysis

Before modeling, we inspect the distribution of each feature and the target, and compute a Pearson correlation matrix. This helps detect skew, outliers, and linear relationships before applying a linear model.
```

- [ ] **Step 2: Add distribution plot code cell**

```python
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

plot_cols = FEATURES + [TARGET_B]
for i, col in enumerate(plot_cols):
    axes[i].hist(df[col], bins=15, edgecolor='black', color='steelblue', alpha=0.7)
    axes[i].set_title(col, fontsize=10)
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Count')

axes[-1].set_visible(False)  # hide unused 8th subplot
plt.suptitle('Feature and Target Distributions (n=50 districts)', fontsize=13, y=1.01)
plt.tight_layout()
plt.show()
```

- [ ] **Step 3: Add correlation heatmap markdown + code cell**

Markdown:
```markdown
### Correlation Heatmap

Pearson correlation between all features and the risk score. Values closer to ±1 indicate stronger linear relationships. This informs which features the Ridge model is likely to weight most heavily.
```

Code:
```python
corr = df[FEATURES + [TARGET_B]].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Pearson Correlation Matrix — Features & Risk Score')
plt.tight_layout()
plt.show()

print("\nCorrelations with risk_score_per_10k (sorted):")
print(corr[TARGET_B].drop(TARGET_B).sort_values(ascending=False).round(3).to_string())
```

---

## Task 5: Approach Decision Documentation

**Files:**
- Modify: `main.ipynb` (append after Task 4 cells)

- [ ] **Step 1: Add approach decision markdown cell**

This cell documents the modeling choices for the reader.

```markdown
## Modeling Approach

### Why Ridge Regression (primary)?
With only **~50 district-level data points** and 6 features, complex non-linear models are prone to overfitting and produce unreliable importance scores. Ridge regression (L2 regularization) is robust at small `n`, produces stable coefficients, and directly answers "how much does each demographic factor push the risk score up or down?"

### Why Random Forest (secondary)?
Included as a comparison to check whether linear assumptions hold. If Ridge and Random Forest agree on feature importance rankings, confidence in the findings is high. If they disagree, it signals non-linearity that the linear model may be missing.

### Why Leave-One-Out Cross-Validation (LOO-CV)?
At n=50, standard k-fold CV (e.g. k=5) leaves only 40 training samples per fold. LOO-CV uses 49 samples for training each time, maximising data efficiency. The R² from LOO-CV is an honest estimate of out-of-sample performance.

### Features used
`pop_density`, `birth_rate`, `death_rate`, `migration_in_rate`, `migration_out_rate`, `net_migration_rate` — all district-level, computed from the three source datasets.
```

---

## Task 6: Part b — Ridge Regression

**Files:**
- Modify: `main.ipynb` (append after Task 5 cells)

- [ ] **Step 1: Add Ridge markdown cell**

```markdown
## Part b — Ridge Regression (Primary Model)

We standardize features inside a `Pipeline` to ensure Ridge coefficients are comparable across features. LOO-CV gives an honest R² estimate. After CV, we refit on the full dataset to extract coefficients for interpretation.
```

- [ ] **Step 2: Add Ridge code cell**

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline

X = df[FEATURES].values
y = df[TARGET_B].values

loo = LeaveOneOut()

ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=1.0))
])

y_pred_ridge = np.zeros_like(y)
for train_idx, test_idx in loo.split(X):
    ridge_pipeline.fit(X[train_idx], y[train_idx])
    y_pred_ridge[test_idx] = ridge_pipeline.predict(X[test_idx])

r2_ridge = r2_score(y, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y, y_pred_ridge))
print(f"Ridge LOO-CV  |  R²: {r2_ridge:.3f}  |  RMSE: {rmse_ridge:.3f}")

# Refit on full data for coefficients
ridge_pipeline.fit(X, y)
ridge_coefs = ridge_pipeline.named_steps['ridge'].coef_

coef_df = pd.DataFrame({
    'feature': FEATURES,
    'coefficient': ridge_coefs
}).sort_values('coefficient', key=abs, ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['tomato' if c < 0 else 'steelblue' for c in coef_df['coefficient']]
ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_title('Ridge Regression — Feature Coefficients (standardized features)')
ax.set_xlabel('Coefficient value')
plt.tight_layout()
plt.show()

print("\nCoefficients (standardized):")
print(coef_df.sort_values('coefficient', key=abs, ascending=False).to_string(index=False))
```

---

## Task 7: Part b — Random Forest Comparison

**Files:**
- Modify: `main.ipynb` (append after Task 6 cells)

- [ ] **Step 1: Add Random Forest markdown cell**

```markdown
## Part b — Random Forest (Comparison Model)

Random Forest can capture non-linear relationships. We use the same LOO-CV protocol and compare R² against Ridge. If both models rank features similarly, the linear model findings are trustworthy.
```

- [ ] **Step 2: Add Random Forest code cell**

```python
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=200, random_state=42)

y_pred_rf = np.zeros_like(y)
for train_idx, test_idx in loo.split(X):
    rf.fit(X[train_idx], y[train_idx])
    y_pred_rf[test_idx] = rf.predict(X[test_idx])

r2_rf = r2_score(y, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y, y_pred_rf))
print(f"Random Forest LOO-CV  |  R²: {r2_rf:.3f}  |  RMSE: {rmse_rf:.3f}")
print(f"Ridge LOO-CV          |  R²: {r2_ridge:.3f}  |  RMSE: {rmse_ridge:.3f}")

# Refit on full data for importance
rf.fit(X, y)
imp_df = pd.DataFrame({
    'feature': FEATURES,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp_df['feature'], imp_df['importance'], color='steelblue')
ax.set_title('Random Forest — Feature Importance')
ax.set_xlabel('Importance score')
plt.tight_layout()
plt.show()

print("\nFeature importance:")
print(imp_df.sort_values('importance', ascending=False).to_string(index=False))
```

---

## Task 8: Part b — Residual Plot

**Files:**
- Modify: `main.ipynb` (append after Task 7 cells)

- [ ] **Step 1: Add residual markdown cell**

```markdown
## Part b — Residual Analysis

A residual plot (actual − predicted) identifies districts the Ridge model struggles with. Districts far from the zero line may have unique characteristics not captured by the demographic features alone.
```

- [ ] **Step 2: Add residual plot code cell**

```python
residuals = y - y_pred_ridge
district_labels = df['district'].values

# Flag top 20% of absolute residuals as outliers
outlier_thresh = np.percentile(np.abs(residuals), 80)

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y_pred_ridge, residuals, alpha=0.7, color='steelblue', edgecolors='black', linewidth=0.3)
ax.axhline(0, color='red', linestyle='--', linewidth=1)
ax.set_xlabel('Predicted Risk Score per 10,000 residents')
ax.set_ylabel('Residual (Actual − Predicted)')
ax.set_title('Ridge Regression — Residual Plot')

for pred, res, name in zip(y_pred_ridge, residuals, district_labels):
    if abs(res) > outlier_thresh:
        ax.annotate(name, (pred, res), fontsize=7, ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Print outlier districts as a table
outlier_df = pd.DataFrame({
    'district': district_labels,
    'actual': y,
    'predicted': y_pred_ridge.round(3),
    'residual': residuals.round(3)
}).reindex(np.argsort(np.abs(residuals))[::-1]).head(10)
print("Top 10 hardest-to-predict districts:")
print(outlier_df.to_string(index=False))
```

---

## Task 9: Part c — Multi-Output Ridge Regression

**Files:**
- Modify: `main.ipynb` (append after Task 8 cells)

- [ ] **Step 1: Add Part c intro markdown cell**

```markdown
## Part c — Multi-Output Regression (per AGroup Type)

Instead of a single risk score, we now predict the **count of each AGroup type** per district simultaneously using `MultiOutputRegressor(Ridge)`.

This answers a finer-grained question: *does a high birth rate lead to more dark/isolated spots specifically, or more crime-prone spots?* One Ridge model is fitted per AGroup, so each target gets its own set of feature coefficients.
```

- [ ] **Step 2: Add Part c data prep + model code cell**

```python
from sklearn.multioutput import MultiOutputRegressor

AGROUP_COLS = [
    'แหล่งมั่วสุม',
    'จุดล่อแหลมต่อการเกิดอาชญากรรม',
    'จุดมืด จุดเปลี่ยว',
    'จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ',
    'ประชากรหนาแน่น/พลุกพล่าน',
    'โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม',
    'จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ',
]

# Count each AGroup per district
agroup_counts = (
    risky_area
    .groupby(['AreaDist', 'AGroup'])
    .size()
    .unstack(fill_value=0)
    .reset_index()
    .rename(columns={'AreaDist': 'district'})
)
for col in AGROUP_COLS:
    if col not in agroup_counts.columns:
        agroup_counts[col] = 0

df_c = df.merge(agroup_counts[['district'] + AGROUP_COLS], on='district')

X_c = df_c[FEATURES].values
Y_c = df_c[AGROUP_COLS].values

mo_ridge = MultiOutputRegressor(
    Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
)

Y_pred_c = np.zeros_like(Y_c, dtype=float)
for train_idx, test_idx in loo.split(X_c):
    mo_ridge.fit(X_c[train_idx], Y_c[train_idx])
    Y_pred_c[test_idx] = mo_ridge.predict(X_c[test_idx])

print("LOO-CV R² per AGroup type:")
for i, col in enumerate(AGROUP_COLS):
    r2_i = r2_score(Y_c[:, i], Y_pred_c[:, i])
    print(f"  {col}: {r2_i:.3f}")
```

---

## Task 10: Part c — Coefficient Heatmap

**Files:**
- Modify: `main.ipynb` (append after Task 9 cells)

- [ ] **Step 1: Add heatmap markdown cell**

```markdown
## Part c — Coefficient Heatmap (Feature → AGroup)

The heatmap shows the Ridge coefficient for each (feature, AGroup) pair. Each row is an AGroup type; each column is a demographic feature. **Blue = positive** (higher feature value → more spots of that type); **Red = negative** (inverse relationship). Magnitude indicates strength.

AGroup labels in English for readability.
```

- [ ] **Step 2: Add coefficient heatmap code cell**

```python
# Refit on full data to extract coefficients
mo_ridge.fit(X_c, Y_c)

# One Ridge estimator per output: extract coefficients
coef_matrix = np.array([
    est.named_steps['ridge'].coef_
    for est in mo_ridge.estimators_
])  # shape: (n_agroups, n_features)

AGROUP_LABELS_EN = [
    'Loitering (5)',
    'Crime-prone (5)',
    'Dark/Isolated (4)',
    'Abandoned (4)',
    'Crowded (3)',
    'Damaged structure (2)',
    'Being fixed (1)',
]

coef_df_c = pd.DataFrame(coef_matrix, index=AGROUP_LABELS_EN, columns=FEATURES)

plt.figure(figsize=(13, 6))
sns.heatmap(
    coef_df_c, annot=True, fmt='.2f', cmap='coolwarm', center=0,
    linewidths=0.5, cbar_kws={'label': 'Ridge Coefficient (standardized)'}
)
plt.title(
    'Multi-output Ridge — Feature Effect on Each AGroup Count\n'
    '(Blue = more spots as feature increases; Red = fewer spots)'
)
plt.xlabel('Demographic Feature')
plt.ylabel('Risk Area Type (weight in parentheses)')
plt.tight_layout()
plt.show()
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] Part b weighted risk score regression — Tasks 3, 5, 6, 7, 8
- [x] Part c multi-output regression — Tasks 9, 10
- [x] Ridge primary + RF comparison — Tasks 6, 7
- [x] LOO-CV — Tasks 6, 7, 9
- [x] EDA with correlation heatmap — Task 4
- [x] Markdown cell per code cell — every task
- [x] Approach decision documented — Task 5
- [x] Risk score normalized per 10k — Task 3
- [x] District name normalization — Task 2

**No placeholders found.**

**Type consistency:**
- `FEATURES` list defined in Task 2, reused in Tasks 3–10
- `TARGET_B` defined in Task 3, reused in Tasks 4–8
- `AGROUP_COLS` defined in Task 9, reused in Task 10
- `loo` (LeaveOneOut instance) defined in Task 6, reused in Tasks 7, 9
- `ridge_pipeline` defined in Task 6 → `r2_ridge`, `y_pred_ridge` consumed in Tasks 7, 8
- `mo_ridge` defined in Task 9, refitted in Task 10

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-23-bangkok-crime-risk-ml.md`.

**Two execution options:**

**1. Subagent-Driven (recommended)** — Fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
