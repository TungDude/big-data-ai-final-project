# Model Logic, Equations & Assumptions

Reference sheet for presentation Q&A. Covers every model and method used in this project.

---

## 1. Ridge Regression

### Logic

Standard linear regression finds a straight line through the data by minimizing how wrong its predictions are. The problem at small sample sizes (n=50) is that it can overfit — it chases every quirk in the training data and performs poorly on new data.

Ridge regression fixes this by adding a **penalty** on the size of the coefficients. The model is now rewarded for being accurate *and* penalized for having large coefficients. This forces it to stay conservative — no single feature can dominate — which makes predictions more stable and generalizable.

The trade-off is a small amount of bias (the model is no longer perfectly fitted to training data) in exchange for much lower variance (it performs more reliably on unseen data). At n=50, this trade-off is almost always worth it.

### Equations

**Ordinary linear regression** (what Ridge replaces) minimizes:

```
Loss = Σᵢ (yᵢ − ŷᵢ)²
```

Where:
- `yᵢ` = actual risk score for district i
- `ŷᵢ` = predicted risk score = β₀ + β₁x₁ᵢ + β₂x₂ᵢ + β₃x₃ᵢ

**Ridge regression** minimizes:

```
Loss = Σᵢ (yᵢ − ŷᵢ)²  +  α × Σⱼ βⱼ²
        ─────────────────    ────────────
        prediction error     penalty term
```

- `α` = regularization strength (we used α = 1.0). Larger α = more shrinkage.
- `βⱼ²` = squared coefficient of feature j. Large coefficients are expensive.

**Closed-form solution:**

```
β = (XᵀX + αI)⁻¹ Xᵀy
```

Without Ridge (α = 0), this is `(XᵀX)⁻¹ Xᵀy` — the standard OLS formula. The `αI` term makes the matrix invertible even when features are collinear, which is exactly why Ridge is stable under multicollinearity.

**Prediction:**

```
risk_score_per_10k = β₀ + β₁(pop_density) + β₂(birth_rate) + β₃(net_migration_rate)
```

Refined coefficients (standardized features):
- β₁ = +0.903 (pop_density)
- β₂ = −6.050 (birth_rate)
- β₃ = −7.049 (net_migration_rate)

### Assumptions

| Assumption | Description | Status in our project |
|-----------|-------------|----------------------|
| Linearity | The relationship between features and target is linear | Accepted — RF (non-linear model) gave R² = 0.076 vs Ridge 0.151, suggesting no strong non-linearity |
| Independence | Each district is an independent observation | Accepted — districts are separate administrative units |
| No perfect multicollinearity | Features should not be exact linear combinations of each other | **Partially violated** — six feature pairs with |r| > 0.80 found; addressed by reducing to 3 features |
| Homoscedasticity | Prediction errors have constant variance across the range of predicted values | Not formally tested; acceptable limitation given the exploratory scope |
| Normality of errors | Residuals are approximately normally distributed | Not formally tested; Ridge is reasonably robust to mild violations |

### Script

> "Ridge regression is essentially linear regression with a built-in safeguard against overfitting. It works by finding the line of best fit through the data, but it also adds a penalty if any feature gets too much influence over the prediction. This is important for us because we only have 50 districts, and without that penalty the model tends to memorize the training data rather than learn the real pattern. The result is that our model explains about 15% of the variation in district risk scores — modest, but meaningful given that we're only using three demographic features."

---

## 2. Random Forest Regressor

### Logic

A single decision tree makes predictions by splitting data on one feature at a time — for example, "if population density > 5,000, go left; otherwise go right" — until it reaches a leaf node that gives a prediction. Decision trees are fast and interpretable but overfit badly, especially on small datasets.

Random Forest fixes this by building **many trees** (200 in our case) and averaging their predictions. Two sources of randomness make the trees different from each other:

1. **Bootstrap sampling:** Each tree is trained on a random sample of districts drawn *with replacement* from the 50 available (some districts appear twice, some not at all).
2. **Feature bagging:** At each split, each tree considers only a random subset of features — it cannot always use the best one. This forces trees to find different patterns.

When you average many noisy-but-diverse trees, errors cancel out and the ensemble is more accurate than any single tree. This is the **bagging** principle (Bootstrap AGGregating).

### Equations

**Split criterion — Mean Squared Error reduction:**

At each node, the tree finds the feature `j` and threshold `t` that maximizes the reduction in MSE:

```
ΔError = MSE(parent) − [ (n_L / n) × MSE(left) + (n_R / n) × MSE(right) ]
```

Where:
- `MSE(node) = (1/n_node) × Σ (yᵢ − ȳ_node)²`
- `n_L`, `n_R` = number of samples in left and right child nodes
- The split that produces the largest ΔError is chosen

**Ensemble prediction:**

```
ŷ_RF = (1/T) × Σₜ₌₁ᵀ fₜ(x)
```

Where:
- `T` = number of trees (200)
- `fₜ(x)` = prediction of tree t for input x
- Final prediction is the simple average across all trees

**Feature importance (Mean Decrease in Impurity):**

```
Importance(j) = Σₜ Σ_nodes [p(node) × ΔError_j(node)] / T
```

Each feature's importance is the average (weighted by node size) reduction in MSE it causes, across all splits that use it, across all trees.

### Assumptions

| Assumption | Description | Status in our project |
|-----------|-------------|----------------------|
| Sufficient data | Needs enough samples to build diverse, reliable trees | **Violated** — n=50 is too small; RF R² = −0.250 on refined model |
| Independence | Observations are independent | Accepted |
| No distributional assumptions | RF makes no assumptions about normality or linearity | ✅ Advantage over Ridge |
| Feature scale invariance | RF is unaffected by feature scale (no standardization needed) | ✅ No scaling required |

**Why RF failed in our project:**  
With only 50 districts and LOO-CV (training on 49 samples per fold), each tree in the forest is trained on a bootstrap sample of roughly 31 unique districts (≈63% of 49). With 3 features, the trees are too shallow and too similar — they overfit to the small training set and generalize poorly. RF needs hundreds of observations to reliably outperform Ridge.

### Script

> "Random Forest builds a large number of decision trees — each one trained on a slightly different random sample of the data — and then averages all their predictions. The idea is that one tree might make a mistake, but the average of 200 diverse trees tends to be much more accurate. We included it as a comparison to check whether our linear model was missing any non-linear patterns. It turned out that with only 50 districts, the Random Forest actually overfits badly and performs worse than Ridge, which told us two things: there are no strong non-linear patterns in our data, and Ridge is the right model for this problem."

---

## 3. MultiOutputRegressor

### Logic

Part c of our analysis asks a different question: instead of predicting one risk score per district, can we predict the count of each of the 7 AGroup types separately? This requires 7 predictions per district instead of 1.

`MultiOutputRegressor` is a wrapper that solves this by training one independent Ridge model per target:
- Model 1: predicts count of loitering spots per district
- Model 2: predicts count of crime-prone spots per district
- ...and so on for all 7 AGroup types

Each model gets the same features (pop_density, birth_rate, net_migration_rate) but learns a separate set of coefficients for its specific target.

### Equations

For each AGroup type `k` (k = 1 to 7), fit a separate Ridge model:

```
countₖ = β₀ₖ + β₁ₖ(pop_density) + β₂ₖ(birth_rate) + β₃ₖ(net_migration_rate)
```

Each model k minimizes its own Ridge loss:

```
Lossₖ = Σᵢ (countₖᵢ − ŷₖᵢ)²  +  α × Σⱼ βⱼₖ²
```

**Coefficient matrix** (rows = features, columns = AGroup types) gives the heatmap in the notebook — each cell `[feature, AGroup]` shows how much that feature pushes up or down the count of that AGroup type.

### Assumptions

Same as Ridge Regression, applied independently to each of the 7 targets. Key additional point: the model assumes the 7 targets are **independent** of each other, which is a simplification — in reality, a district with many dark spots might also tend to have many loitering spots. A model that accounts for target correlations (e.g., multivariate regression) could theoretically do better, but requires more data.

### Script

> "For part of our analysis, we wanted to predict not just an overall risk score but how many spots of each specific type — loitering spots, abandoned areas, dark spots, and so on — a district would have. Since there are seven types, we used a wrapper that simply trains seven separate models, one for each type, all using the same three demographic features. The result was that all seven models performed poorly, which is actually an important finding: it tells us that knowing a district's birth rate or migration pattern gives you essentially no information about what kind of crime risk spots it will have. The overall quantity of spots has some demographic signal, but the specific types do not."

---

## 4. Leave-One-Out Cross-Validation (LOO-CV)

### Logic

Any model looks artificially good when evaluated on the same data it was trained on — it has effectively memorized the answers. Cross-validation estimates how well the model would perform on data it has never seen.

LOO-CV is the most data-efficient form of cross-validation:

1. Hold out district 1. Train the model on the remaining 49 districts. Predict for district 1.
2. Hold out district 2. Train the model on the remaining 49 districts. Predict for district 2.
3. Repeat until every district has been held out exactly once.
4. Collect all 50 predictions and compute R² and RMSE against the actual values.

Every prediction was made by a model that had **never seen** that district's data, so the final R² is a genuine estimate of out-of-sample performance.

### Equations

**LOO-CV R²:**

```
R²_LOO = 1 − [ Σᵢ (yᵢ − ŷᵢ₍₋ᵢ₎)² ] / [ Σᵢ (yᵢ − ȳ)² ]
```

Where:
- `ŷᵢ₍₋ᵢ₎` = prediction for district i from the model trained on all districts **except** i
- `ȳ` = mean of all actual risk scores
- Numerator = total squared prediction error (using held-out predictions)
- Denominator = total variance in the target

**RMSE:**

```
RMSE_LOO = √[ (1/n) × Σᵢ (yᵢ − ŷᵢ₍₋ᵢ₎)² ]
```

**Why LOO over k-fold CV (e.g. 5-fold):**

| | LOO-CV | 5-fold CV |
|--|--------|-----------|
| Training set size per fold | n − 1 = 49 | 0.8 × n = 40 |
| Number of model fits | 50 | 5 |
| Data efficiency | Maximum | Wastes 20% per fold |
| Appropriate for | n < 100 | n > 100 |

At n=50, losing 10 training samples per fold (5-fold) is a significant loss. LOO-CV uses 49 samples every time — the maximum possible.

### Script

> "Cross-validation is how we make sure our model's performance numbers are honest and not just a result of the model memorizing its own training data. Leave-one-out means we train the model 50 times, each time leaving out one district and testing whether the model can correctly predict that district's risk score without having seen it. We chose this approach — rather than the more common 5-fold version — because we only have 50 districts, and every data point matters. The R² of 0.151 we report is the performance on those held-out predictions, so it reflects how the model would actually do on a new district it has never seen."

---

## 5. Kruskal-Wallis Test

### Logic

We want to test whether the seven AGroup types of crime spots are located at different distances from the nearest temple. Intuitively: do loitering spots, dark spots, and abandoned areas all cluster at similar distances from temples, or do certain types tend to be found further away?

Rather than comparing raw distance values (which would require assumptions about the data's distribution), Kruskal-Wallis works by **ranking** all observations. It pools all 627 crime spots, ranks them from closest (rank 1) to furthest (rank 627) from a temple, and then asks: are the ranks distributed evenly across the seven groups, or does one group tend to hold the top ranks (furthest) while another holds the bottom (closest)?

If ranks were evenly distributed, each group's average rank would be close to the overall average rank (627+1)/2 = 314. A large deviation from 314 in any group signals a genuine difference.

### Equations

**Step 1 — Rank all N = 627 observations jointly:**

```
Rank all nearest_temple_m values from 1 (shortest) to N = 627 (longest)
```

**Step 2 — Compute H statistic:**

```
H = [12 / (N(N+1))] × Σₖ [nₖ × (R̄ₖ − R̄)²]
```

Where:
- `N` = total observations = 627
- `K` = number of groups = 7 (one per AGroup type)
- `nₖ` = number of observations in group k
- `R̄ₖ` = mean rank of group k
- `R̄` = overall mean rank = (N+1)/2 = 314

**Step 3 — Compare H to chi-squared distribution:**

```
H ~ χ²(df = K − 1 = 6)
```

A chi-squared value of 28.3 with df = 6 gives p = 0.0001.

**Intuition of the formula:**  
The term `nₖ × (R̄ₖ − R̄)²` measures how far group k's average rank deviates from the expected centre, weighted by group size. If all groups have the same distribution, these deviations should be small. Summing across all groups and scaling by `12 / N(N+1)` (a normalizing constant) produces H, which follows the chi-squared distribution under the null hypothesis.

**Our result unpacked:**

| Group | n | Mean rank (approx) | Deviation from 314 |
|-------|---|-------------------|-------------------|
| Damaged structure | 9 | ~120 | −194 (much closer than average) |
| Loitering | 52 | ~210 | −104 |
| Being fixed | 16 | ~220 | −94 |
| Crowded | 75 | ~230 | −84 |
| Crime-prone | 116 | ~265 | −49 |
| Dark/Isolated | 296 | ~310 | −4 (near average) |
| **Abandoned** | **63** | **~490** | **+176 (much further than average)** |

Abandoned and Damaged structure are the extreme groups pulling H upward.

### Assumptions

| Assumption | Status |
|-----------|--------|
| Independence — observations within and across groups are independent | ✅ Each crime spot is a separate location |
| Ordinal or continuous data | ✅ Distance in metres is continuous |
| At least 5 observations per group | ⚠️ Damaged structure (n=9) and Being fixed (n=16) are small; results for those specific groups are less reliable |
| **No normality required** | ✅ This is the key advantage over ANOVA |
| **No equal variance required** | ✅ Groups can have very different spreads |

### Script

> "The Kruskal-Wallis test is how we checked whether the seven types of crime spots are genuinely located at different distances from the nearest temple, or whether the differences we see could just be coincidence. The way it works is: instead of comparing the actual distance numbers — which can be unreliable when data is skewed — it converts everything to rankings. So the spot closest to a temple gets rank 1, the furthest gets rank 627, and we ask whether certain types of spots consistently hold the high ranks or the low ranks. We got H = 28.3 and p = 0.0001, which means there is only a 0.01% chance of seeing this kind of separation by random chance. The abandoned and illegal dumping spots were ranked much higher — that is, much further from temples — than any other type, which confirms that finding is statistically real and not just noise in the data."

---

## Summary — Which Method Does What

| Method | Type | Question it answers | Our result |
|--------|------|--------------------|-----------| 
| Ridge Regression | Predictive model | How much do demographics explain district risk? | R² = 0.151 |
| Random Forest | Predictive model (comparison) | Is the relationship non-linear? | R² = −0.250 (no) |
| MultiOutputRegressor | Predictive model | Can demographics predict each AGroup count? | All R² < 0 (no) |
| LOO-CV | Validation strategy | Are our R² estimates honest? | Yes — trained on held-out data |
| Kruskal-Wallis | Statistical test | Do AGroup types sit at different temple distances? | H = 28.3, p = 0.0001 (yes) |
