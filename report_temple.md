# Bangkok Crime Risk — Temple Analysis Report

**Date:** 2026-04-23  
**Notebook:** `with_temple.ipynb`  
**Extends:** `report.md` (main analysis)

---

## 1. Goal

Test whether the presence and proximity of Buddhist temples in Bangkok districts has any measurable effect on:

1. **District-level risk** — does raw temple count, added as an extra feature, improve the predictive model for weighted risk score per capita?
2. **Spot-level risk type** — does physical proximity to the nearest temple differ across the 7 AGroup risk categories, and is that difference statistically significant?

---

## 2. Data

| Source | Used for |
|--------|----------|
| `temple_list.csv` | 460 Bangkok temples with GPS coordinates and district |
| `bkk-crimerate.csv` | 627 crime risk spots with GPS coordinates and AGroup |
| `pop_dense.csv` + `birth_death_migrate.csv` | Demographic features (same as main analysis) |

All 460 Bangkok temples have coordinates. All 627 crime spots have coordinates.

---

## 3. Feature Design Rationale

**District-level: raw `temple_count`** (not per capita).  
Temple count per 10,000 residents was initially considered but rejected because both that feature and the target (`risk_score_per_10k`) are divided by district population. The shared denominator creates a spurious mathematical correlation (r = +0.79, p ≈ 0) that does not reflect a genuine relationship. Raw temple count (r = +0.14, p = 0.32) is the honest measure.

**Spot-level: raw distance in metres.**  
Nearest-temple distance is computed as the minimum Euclidean distance from each crime spot to any Bangkok temple, converted from degrees to metres (1° ≈ 111,000 m). No normalisation is needed since this is already a physically meaningful quantity.

---

## 4. Analysis 1 — District-Level Model with Temple Count

Raw `temple_count` was added as a 7th feature to the demographic model and evaluated with Ridge Regression and Random Forest under Leave-One-Out CV.

| Model | Baseline R² (demographics only) | + temple_count R² | Change |
|-------|----------------------------------|-------------------|--------|
| Ridge | 0.118 | 0.102 | −0.016 |
| Random Forest | 0.076 | 0.074 | −0.002 |

**Result: temple count does not improve the district model.** It slightly reduces Ridge R², meaning it introduces noise without contributing signal. Adding mean nearest-temple distance as a second temple feature (Analysis 3) makes performance worse still (Ridge R² = 0.078).

**Why?** The relationship between temple count and risk is inconsistent at district level:

| District | Temples | Risk score / 10k |
|----------|---------|-----------------|
| บางกอกน้อย | 32 (most) | 4.2 (low) |
| ตลิ่งชัน | 31 | 6.6 |
| พระนคร | 22 | 20.8 (high) |
| สัมพันธวงศ์ | — | 38.2 (highest) |

Temple counts are highest in traditional Thon Buri districts that are low-risk. The dense, high-risk central districts (Chinatown area) have average temple counts but extreme risk. Temple count is primarily a proxy for historical urbanisation age, which is already partially captured by population density.

---

## 5. Analysis 2 — Spot-Level: Nearest Temple Distance by AGroup

For each of the 627 crime spots, the straight-line distance to the nearest Bangkok temple was computed.

### Distance by AGroup type

| AGroup Type | Weight | Mean distance (m) | Median distance (m) |
|-------------|--------|------------------|---------------------|
| Damaged structure needing repair | 2 | 474 | 390 |
| Loitering / hangout | 5 | 746 | 443 |
| Being fixed (addressed) | 1 | 768 | 792 |
| Densely crowded areas | 3 | 806 | 667 |
| Crime-prone spots | 5 | 900 | 660 |
| Dark / isolated spots | 4 | 961 | 622 |
| **Abandoned / illegal dumping** | **4** | **1,404** | **1,450** |

### Kruskal-Wallis Test

**H = 28.302, p = 0.0001**

The difference in nearest-temple distance across AGroup types is **highly statistically significant**. At least one group's distribution differs from the others.

**Largest contrast:** Abandoned / dumping spots (mean 1,404 m) are nearly **twice as far** from temples as loitering spots (mean 746 m) and almost **three times as far** as damaged-structure spots (mean 474 m).

### Interpretation

- **Loitering and damaged-structure spots cluster near temples.** Temples are embedded in active residential and commercial areas — the same environments that generate informal gatherings and infrastructure maintenance backlogs. Close proximity to community institutions is associated with these spot types.
- **Abandoned land and illegal dumping sites are far from temples.** These spots occur on the urban fringe or in neglected pockets that are physically disconnected from community anchors. The nearest-temple distance acts as an indirect measure of how embedded a location is in an active neighbourhood.
- **Dark/isolated spots** are moderately distant (961 m median 622 m), reflecting their nature: present throughout the city but less concentrated in the very dense temple-rich core.

---

## 6. Analysis 3 — District Model with Both Temple Features

Adding both `temple_count` and `mean_nearest_temple_m` (mean distance from each district's crime spots to the nearest temple):

| Model | R² |
|-------|----|
| Ridge (demographics only) | 0.118 |
| Ridge + both temple features | 0.078 |

Performance degrades further. The `mean_nearest_temple_m` feature correlates moderately with the target at district level (r = −0.37) but this correlation is largely explained by population density — denser central districts have more temples and shorter distances, and are also higher risk. Once density is in the model, mean temple distance adds redundant information.

---

## 7. Summary of Findings

| Question | Finding |
|----------|---------|
| Does temple count improve the district risk model? | **No** — slightly worsens Ridge R² (0.118 → 0.102) |
| Does temple count per capita correlate with risk? | **Yes, but spuriously** — both share a population denominator |
| Does nearest-temple distance differ by AGroup type? | **Yes, significantly** (Kruskal-Wallis p = 0.0001) |
| Which AGroup is furthest from temples? | Abandoned / illegal dumping (~1,400 m) |
| Which AGroup is closest to temples? | Damaged structure / Loitering (~470–750 m) |

### When to use which result

**Use the main analysis (`report.md`) for:**
- Predicting or explaining overall district risk scores
- Understanding which demographic features drive district-level risk
- The Ridge district-level model (R² = 0.118 baseline)

**Use the temple analysis for:**
- Understanding the *spatial character* of each risk type
- The spot-level finding: temple proximity reliably distinguishes abandoned/dumping spots from the other categories
- Communicating why certain crime types cluster in certain physical environments

The temple proximity finding does not improve the district-level prediction, but it is **the most statistically robust result in either notebook** (p = 0.0001 vs. the district model's modest R² of 0.118). It tells us something real: abandoned and illegal dumping spots are structurally isolated from community anchors, which has actionable implications for site selection in urban safety interventions.

---

## 8. Limitations

- Distance is computed as straight-line (Euclidean), not road-network distance. Actual travel time may differ, especially near canals and highways.
- The 460-temple dataset may be incomplete. Shrines, mosques, and churches are not included, which could matter for some districts.
- The Kruskal-Wallis test shows *some* group differs, but does not identify *which* pairs differ. A post-hoc Dunn test with correction would be the formal next step to isolate the abandoned vs. the rest contrast.
