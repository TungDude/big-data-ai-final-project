# Bangkok Crime Risk ML — Design Spec
**Date:** 2026-04-23

## Goal

Find the relationship between district-level demographic factors (births, deaths, migration, population density) and the riskiness of areas in Bangkok, as catalogued in the BKK crime-rate dataset.

---

## Data Sources

| File | Rows | Level | Key column |
|------|------|-------|------------|
| `data/bkk-crimerate.csv` | 627 | Individual risk spot | `AreaDist` (district name) |
| `data/pop_dense.csv` | 51 | District | `เขต` |
| `data/birth_death_migrate.csv` | 51 | District | `สำนักงานเขต` |

All three datasets are joined at district level (~50 Bangkok districts after name normalization).

---

## AGroup Risk Weights

The `AGroup` column classifies each risk spot into one of 7 categories. Agreed severity weights:

| Weight | AGroup (Thai) | Meaning |
|--------|--------------|---------|
| 5 | แหล่งมั่วสุม | Loitering/hangout spots |
| 5 | จุดล่อแหลมต่อการเกิดอาชญากรรม | Crime-prone spots |
| 4 | จุดมืด จุดเปลี่ยว | Dark/isolated spots |
| 4 | จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ | Abandoned areas / illegal dumping |
| 3 | ประชากรหนาแน่น/พลุกพล่าน | Densely crowded areas |
| 2 | โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม | Damaged structure needing repair |
| 1 | จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ | Area being fixed (already addressed) |

---

## Feature Engineering (District Level)

| Feature | Formula |
|---------|---------|
| `population_density` | From pop_dense (already computed, people/km²) |
| `birth_rate` | (births_male + births_female) / population |
| `death_rate` | (deaths_male + deaths_female) / population |
| `migration_in_rate` | (in_male + in_female) / population |
| `migration_out_rate` | (out_male + out_female) / population |
| `net_migration_rate` | migration_in_rate − migration_out_rate |

Population figure comes from pop_dense.

---

## Target Variables

### Part b — Weighted Risk Score
```
risk_score_per_10k = Σ(spot_count_in_group × group_weight) / population × 10,000
```
Single continuous target per district. Normalized by population to remove district-size bias.

### Part c — Per-AGroup Counts
One count per AGroup category per district (7 targets). Used in the multi-output model.

---

## Model Design

### Approach Decision
Primary model is **Ridge Regression** (linear, regularized). Secondary comparison is **Random Forest Regressor**. Rationale: with only ~50 district-level data points, complex non-linear models are prone to overfitting and produce unreliable importance scores. Ridge is robust at small n. Random Forest is included specifically to check whether linear assumptions hold — if both models agree on feature importance, confidence in the findings increases.

Cross-validation strategy: **Leave-One-Out CV** (LOO-CV), the most data-efficient strategy at n=50.

### Part b — Weighted Risk Score Regression
1. EDA: distribution plots of risk score and features; Pearson correlation heatmap
2. Ridge Regression with LOO-CV → R², coefficients, feature importance bar chart
3. Random Forest with LOO-CV → R², feature importance bar chart
4. Residual plot to identify outlier districts

### Part c — Multi-Output Regression
5. `MultiOutputRegressor(Ridge)` predicting count of each AGroup per district
6. Coefficient heatmap: rows = features, columns = AGroup types, color = coefficient magnitude

---

## Notebook Structure

Each code cell is preceded by a markdown cell explaining what it does and why. A dedicated markdown cell before the modeling section documents the approach decision (Ridge + RF, LOO-CV rationale).

---

## Constraints & Limitations

- n ≈ 50 districts — small sample, results should be interpreted as exploratory/descriptive rather than definitive
- Demographic data is cross-sectional (single year); crime spot data covers fiscal years 2567–2568 (Thai calendar)
- District name normalization required across the three datasets
- AGroup weights are manually assigned; sensitivity to weight choices is not formally tested
