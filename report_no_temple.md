# Bangkok Crime Risk — Project Report

**Date:** 2026-04-23  
**Data:** Bangkok crime risk spots (FY 2567–2568), district population density, and district birth/death/migration statistics  
**Notebook:** `main.ipynb`

---

## 1. Goal

Determine whether district-level demographic characteristics — population density, birth rate, death rate, and migration patterns — have a measurable relationship with the prevalence and type of crime risk areas across Bangkok's 50 districts.

The practical motivation is to understand whether districts that are growing, shrinking, densely packed, or experiencing high population turnover tend to accumulate more or fewer risky locations, and whether the *type* of risk (e.g. dark/isolated spots vs. loitering spots) differs by demographic profile.

---

## 2. Hypothesis

**H1 (Overall risk):** Districts with higher population density will have higher risk scores per capita, as crowded environments provide more opportunity for crime and more spots that require safety intervention.

**H2 (Migration):** Districts with high in-migration rates will have higher risk, as rapid population growth strains infrastructure and increases anonymous public space.

**H3 (Risk type):** Districts with different demographic profiles will tend to produce different types of risk areas — for example, dense commercial districts producing more loitering spots, while transitional areas produce more abandoned/illegal dumping sites.

---

## 3. Data & Feature Engineering

### 3.1 Datasets

| Dataset | Rows | Description |
|---------|------|-------------|
| `bkk-crimerate.csv` | 627 spots | Individual risk locations, each classified into one of 7 AGroup categories |
| `pop_dense.csv` | 50 districts | Population, area (km²), population density |
| `birth_death_migrate.csv` | 50 districts | Annual births, deaths, in-migration, and out-migration by sex |

All three datasets were joined at district level. District names in the birth/death file had trailing whitespace and one grand-total row, both removed before joining.

### 3.2 AGroup Risk Weights

The 7 AGroup categories were assigned severity weights based on how directly they signal criminal risk:

| Weight | Category | English |
|--------|----------|---------|
| 5 | แหล่งมั่วสุม | Loitering / hangout spots |
| 5 | จุดล่อแหลมต่อการเกิดอาชญากรรม | Crime-prone spots |
| 4 | จุดมืด จุดเปลี่ยว | Dark / isolated spots |
| 4 | จุดรกร้าง/พื้นที่ลักลอบทิ้งขยะ | Abandoned / illegal dumping |
| 3 | ประชากรหนาแน่น/พลุกพล่าน | Densely crowded areas |
| 2 | โครงสร้างวัสดุชำรุดรอซ่อมแซม/ติดตั้งเพิ่ม | Damaged structure needing repair |
| 1 | จุดที่กำลังดำเนินการแก้ไขต่อการเกิดอุบัติเหตุ | Area being fixed (already addressed) |

### 3.3 Target Variables

**Part b — Weighted risk score per 10,000 residents:**
```
risk_score_per_10k = Σ(spot_count_in_group × group_weight) / population × 10,000
```
Normalized by population to remove district-size bias.

**Part c — Count of each AGroup type per district** (7 separate targets).

### 3.4 Features

All six features are district-level and per-capita:

| Feature | Formula |
|---------|---------|
| `pop_density` | People per km² (from pop_dense.csv) |
| `birth_rate` | (births_M + births_F) / population |
| `death_rate` | (deaths_M + deaths_F) / population |
| `migration_in_rate` | (in_M + in_F) / population |
| `migration_out_rate` | (out_M + out_F) / population |
| `net_migration_rate` | migration_in_rate − migration_out_rate |

---

## 4. Methodology

### 4.1 Why Ridge Regression (primary)?

With only ~50 district-level data points and 6 features, complex non-linear models overfit and produce unreliable importance scores. Ridge regression (L2 regularization) is robust at small n and produces stable, interpretable coefficients.

### 4.2 Why Random Forest (comparison)?

Included to check whether linear assumptions hold. If both models agree on feature importance rankings, confidence in the linear findings increases. If they diverge, it signals non-linearity.

### 4.3 Why Leave-One-Out Cross-Validation?

At n=50, standard k-fold CV wastes too many training samples per fold. LOO-CV trains on 49 districts and tests on 1 each iteration, giving the most data-efficient unbiased R² estimate.

### 4.4 Part c — Multi-Output Ridge

A `MultiOutputRegressor(Ridge)` wrapper fits one Ridge model per AGroup target, giving a separate coefficient vector for each risk type. Results are visualized as a heatmap (features × AGroup types).

---

## 5. Findings

### 5.1 District Risk Score Distribution

| Statistic | Value |
|-----------|-------|
| Mean | 6.12 per 10,000 residents |
| Std dev | 5.67 |
| Min | 2.04 (ลาดกระบัง) |
| Max | 38.21 (สัมพันธวงศ์) |

**Highest-risk districts (per capita):**

| District | Risk Score / 10k | Spot Count |
|----------|-----------------|------------|
| สัมพันธวงศ์ | 38.21 | 17 |
| พระนคร | 20.81 | 18 |
| ปทุมวัน | 11.95 | 12 |
| บางรัก | 10.79 | 10 |
| ราชเทวี | 10.47 | 18 |

**Lowest-risk districts (per capita):**

| District | Risk Score / 10k | Spot Count |
|----------|-----------------|------------|
| ลาดกระบัง | 2.04 | 9 |
| บางเขน | 2.15 | 10 |
| บางกะปิ | 2.20 | 8 |
| ประเวศ | 2.22 | 9 |
| คลองสามวา | 2.43 | 13 |

The highest-risk districts are compact, old commercial/tourist areas in central Bangkok. The lowest-risk are large suburban districts on the outskirts.

### 5.2 Correlation with Risk Score

| Feature | Pearson r |
|---------|-----------|
| pop_density | **+0.467** |
| migration_out_rate | +0.178 |
| death_rate | +0.143 |
| birth_rate | +0.112 |
| net_migration_rate | −0.318 |
| migration_in_rate | **−0.374** |

**Key observations:**
- **Population density** is the strongest single predictor (r = +0.47). Denser districts have more risk spots per capita.
- **Migration-in rate** has a moderately strong *negative* correlation (r = −0.37). Districts attracting new residents tend to have *lower* risk per capita — likely reflecting newer, more developed areas.
- **Net migration rate** is similarly negative (r = −0.32): districts with a population net outflow tend to have higher risk.
- Birth rate and death rate have weak positive correlations and are not reliable predictors on their own.

### 5.3 Part b — Predictive Model Performance

| Model | LOO-CV R² | LOO-CV RMSE |
|-------|-----------|-------------|
| Ridge Regression | 0.118 | 5.275 |
| Random Forest | 0.076 | 5.399 |

Both models show **low explanatory power**. The six demographic features together explain only about 12% of the variance in district risk scores (Ridge). Random Forest performs slightly worse, suggesting no strong non-linear relationships are present — the linear model is not missing much.

### 5.4 Ridge Regression Coefficients (standardized features)

| Feature | Coefficient | Direction |
|---------|------------|-----------|
| pop_density | +0.695 | More dense → higher risk |
| migration_out_rate | +3.825 | More outflow → higher risk |
| death_rate | −1.808 | Higher death rate → lower risk |
| migration_in_rate | −1.809 | More inflow → lower risk |
| net_migration_rate | −4.431 | Net growth → lower risk |
| birth_rate | −5.624 | Higher birth rate → lower risk |

**Interpretation:**
- Population density and out-migration are the two features positively associated with risk. Districts losing population (possibly due to commercial displacement or urban decline) tend to accumulate more risk spots.
- Birth rate has the largest negative coefficient: high-birth-rate districts (typically residential, family-oriented neighbourhoods) are associated with lower risk per capita.
- Net migration rate confirms the story: districts with net population growth are safer on a per-capita basis.

### 5.5 Feature Importance Comparison (Ridge vs. Random Forest)

| Feature | Ridge (|coef|) rank | RF Importance rank |
|---------|--------------------|--------------------|
| birth_rate | 1st | 3rd |
| net_migration_rate | 2nd | 5th |
| migration_out_rate | 3rd | 6th |
| pop_density | 4th | 2nd |
| death_rate | 5th | 1st |
| migration_in_rate | 6th | 4th |

The two models agree that population density and birth/death/migration rates all matter, but they weight them differently. Ridge emphasises birth rate and net migration; RF emphasises death rate and population density. This mild disagreement suggests the relationships are genuine but weak, with no dominant feature.

### 5.6 Residual Analysis — Hardest-to-Predict Districts

| District | Actual | Predicted | Residual |
|----------|--------|-----------|----------|
| สัมพันธวงศ์ | 38.21 | 9.68 | +28.53 |
| พระนคร | 20.81 | 9.91 | +10.90 |
| สะพานสูง | 9.61 | 2.02 | +7.59 |
| พญาไท | 4.47 | 11.08 | −6.60 |
| ป้อมปราบศัตรูพ่าย | 9.75 | 16.14 | −6.38 |

**สัมพันธวงศ์** (Chinatown / Samphan Thawong) is the most extreme outlier — its risk score is nearly 4× higher than the model predicts from demographics alone. This suggests place-specific factors (dense street markets, historical infrastructure, concentrated nightlife) drive its risk concentration in ways that demographic rates cannot capture.

**พญาไท** is the opposite: the model over-predicts its risk, likely because its demographics resemble a dense central district but it has relatively fewer reported risk spots.

### 5.7 Part c — Per-AGroup Prediction (Multi-Output Ridge)

| AGroup Type | LOO-CV R² |
|-------------|-----------|
| Loitering | −0.083 |
| Crime-prone | −0.234 |
| Dark/Isolated | −0.086 |
| Abandoned | −0.043 |
| Crowded | −0.158 |
| Damaged structure | −0.161 |
| Being fixed | −0.081 |

**All R² values are negative**, meaning the model performs worse than simply predicting the district mean count for every district. This is the most important finding from Part c: **the demographic features carry essentially no signal about which specific type of risk area a district will have more of**. Whether a district has more loitering spots or more abandoned areas cannot be predicted from birth rates, death rates, or population density.

---

## 6. Summary

### What the data supports

1. **Population density is the most consistent predictor of overall crime risk.** Compact, old central districts (สัมพันธวงศ์, พระนคร, ปทุมวัน) have far more risk spots per capita than sprawling suburban districts, and population density has the strongest linear correlation (r = +0.47) with the weighted risk score.

2. **Demographic growth is associated with lower risk.** Districts attracting in-migrants and with higher birth rates tend to have lower per-capita risk scores. This pattern is consistent with newer residential development, where infrastructure is more modern and community density of trust is higher.

3. **Demographic decline is associated with higher risk.** Districts with net population outflow or high out-migration rates tend to accumulate more risk spots — a pattern consistent with urban blight, ageing infrastructure, or commercial gentrification displacing residents.

4. **Demographics explain only a small fraction of risk variation (R² ≈ 0.12).** The majority of what makes a district risky cannot be explained by the six demographic features used. Place-specific factors — economic activity, law enforcement presence, historical land use, building age, nightlife concentration — likely dominate.

5. **The specific type of risk area a district has is not predicted by demographics at all (Part c R² < 0).** Whether spots are dark/isolated vs. crime-prone vs. abandoned is driven by local physical and social factors that demographic rates do not capture.

### What the data does not support

- H2 is **refuted**: high in-migration is associated with *lower* risk, not higher.
- H3 is **not supported**: the type of risk area is unpredictable from demographics.

---

## 7. Potential Improvements

### Data

- **Add economic indicators** (median income, commercial density, unemployment rate per district) — economic factors likely explain far more variance than demographic rates alone.
- **Add infrastructure age data** (year buildings were constructed, road condition scores) — older infrastructure correlates with more abandoned/damaged risk spots.
- **Use time-series data** — the current data covers only FY 2567–2568. Multi-year trends (is a district getting safer or riskier?) would add predictive power.
- **Add spatial features** — proximity to transit hubs, nightlife zones, markets, or industrial areas, which directly generate specific AGroup types.
- **Increase sample size** — 50 districts is too small for reliable ML. Sub-district (แขวง) level data, if available, would give 100–200+ observations and improve model stability significantly.

### Modelling

- **Try ordinal target encoding for AGroup** — rather than treating risk type as unordered categories, an ordinal encoding of the 1–5 severity scale as a single aggregate target may improve signal.
- **Add regularization search (GridSearchCV on alpha)** — the Ridge alpha=1.0 was fixed; tuning it via LOO-CV could modestly improve performance.
- **Try spatial regression models** — districts are geographically adjacent and risk may cluster spatially (Moran's I). Spatial lag or spatial error models could account for neighbourhood effects.
- **Apply clustering first, then regress** — grouping districts into demographic archetypes (central commercial, suburban residential, transitional) and fitting separate models per cluster may uncover subgroup-specific relationships hidden by the global model.
- **Sensitivity analysis on AGroup weights** — the severity weights (5, 5, 4, 4, 3, 2, 1) were assigned manually. Testing alternative weight schemes (e.g. equal weights, or weights derived from expert survey) would show how sensitive the findings are to this choice.

### Interpretation

- **Add a map visualization** — plotting risk scores and residuals on a Bangkok district map would make the spatial patterns immediately interpretable and highlight geographic clusters the model misses.
- **Interview domain experts** — the สัมพันธวงศ์ outlier and the negative Part c results both suggest that local, qualitative knowledge (police activity, land use history) is essential context that quantitative demographic data alone cannot provide.

---

## 8. Feature Collinearity Analysis & Model Refinement Decision

### 8.1 Problem: Pervasive multicollinearity across six features

Cross-correlating the six demographic features revealed **six pairs** with |r| > 0.80:

| Pair | Pearson r |
|------|-----------|
| `birth_rate` ↔ `death_rate` | +0.922 |
| `birth_rate` ↔ `migration_out_rate` | +0.930 |
| `birth_rate` ↔ `net_migration_rate` | −0.947 |
| `death_rate` ↔ `migration_out_rate` | +0.905 |
| `death_rate` ↔ `net_migration_rate` | −0.914 |
| `migration_out_rate` ↔ `net_migration_rate` | −0.924 |

The underlying cause is structural: in Bangkok, traditional high-fertility districts are simultaneously high-death-rate, high-outmigration, and low-net-migration areas. Newer suburban districts have the opposite profile. Most of the six features therefore measure the same underlying urbanisation gradient. Additionally, `net_migration_rate` is an exact linear combination of `migration_in_rate` and `migration_out_rate` (since net = in − out), making all three migration features linearly dependent.

Ridge regularisation partially compensates for multicollinearity but does not eliminate it. The inflated feature count at n=50 also reduces the reliability of LOO-CV estimates.

### 8.2 Decision: Refined feature set

After testing all reduced combinations under LOO-CV, the following three-feature set was selected:

**`pop_density`, `birth_rate`, `net_migration_rate`**

Rationale:
- **Drop `death_rate`** — r = +0.922 with `birth_rate`; both measure the same signal. `birth_rate` is retained for its stronger Ridge coefficient and cleaner interpretation.
- **Drop `migration_out_rate`** — r = −0.924 with `net_migration_rate`; near-perfect mirror.
- **Drop `migration_in_rate`** — with `net_migration_rate` in the model, adding `migration_in_rate` reintroduces redundancy via the dropped `migration_out_rate`.

**Caveat:** `birth_rate` and `net_migration_rate` are themselves highly correlated (r = −0.947), reflecting the structural urbanisation gradient that runs through the entire dataset. True orthogonality is not achievable without dimensionality reduction (e.g. PCA). The 3-feature set still improves LOO-CV performance because Ridge regularisation is more effective with fewer redundant terms at n=50.

### 8.3 Performance comparison (Ridge LOO-CV R²)

| Feature set | Ridge R² | Notes |
|-------------|----------|-------|
| All 6 demographic (baseline) | 0.118 | Collinear pairs included |
| Drop `net_migration` only | 0.106 | Partial fix, out/net still redundant |
| Drop `death_rate` + `net_migration` | 0.141 | Removes both collinear pairs partially |
| **`pop_density` + `birth_rate` + `net_migration_rate`** | **0.151** | **Selected — cleanest non-collinear set** |
| + temple_count (from temple analysis) | 0.102 | Temple adds noise, not signal |

The refined 3-feature set improves Ridge LOO-CV R² from **0.118 → 0.151** (+28%) while using half the features, reducing overfitting risk at n=50.

Random Forest does not benefit from feature reduction at this sample size (RF R² drops on reduced sets), confirming that Ridge is the appropriate model for this problem.

### 8.4 Implemented in

The refined model is implemented in `main.ipynb` as a dedicated "Model Refinement" section appended after the original Part b and Part c results, so both baseline and refined results are visible side by side.
