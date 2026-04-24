# Technical Glossary — Bangkok Crime Risk Project

Prepared for post-presentation Q&A. Each entry covers: what it is, why we used it, and likely follow-up questions with answers.

---

## Models

### Ridge Regression

**What it is:**  
A linear regression model that adds a penalty term (L2 regularization) to the loss function. Instead of minimizing only the prediction error, it also penalizes large coefficient values. This prevents any single feature from dominating the model when features are correlated or the dataset is small.

The formula it minimizes is:  
`Σ(actual − predicted)² + α × Σ(coefficient²)`  
where `α` is the regularization strength (we used α = 1.0).

**Why we used it:**  
We had only ~50 data points (one per Bangkok district) and 6 features. At small sample sizes, ordinary linear regression (OLS) can overfit — it memorises the training data rather than learning the general pattern. Ridge controls this by shrinking coefficients, making the model more stable and reliable on unseen data.

**Likely questions:**

> *Why not ordinary linear regression?*  
> With n=50 and 6 correlated features, OLS is unstable — small changes in the data cause large swings in coefficients. Ridge regularization stabilizes those estimates.

> *Why α = 1.0? Did you tune it?*  
> We fixed α = 1.0 as a reasonable default. Tuning it via grid search within LOO-CV would be a meaningful improvement — this is listed in the report as a future step.

> *What does "standardized features" mean?*  
> Before fitting Ridge, we scale all features to have mean = 0 and standard deviation = 1 (see StandardScaler below). This ensures the regularization penalty treats all features equally — otherwise a feature measured in large units would get a smaller coefficient and be under-penalized by comparison.

---

### Random Forest Regressor

**What it is:**  
An ensemble model that builds many decision trees, each trained on a random subset of the data and a random subset of features, then averages their predictions. It can capture non-linear relationships that a linear model cannot.

**Why we used it:**  
As a **comparison model** only. The goal was to check whether the linear assumptions of Ridge were missing something — if both models agreed on which features matter, our Ridge findings are more trustworthy. If they disagreed significantly, it would signal non-linearity.

**Likely questions:**

> *Why didn't you use Random Forest as the main model if it can handle non-linearity?*  
> With only 50 districts, RF is prone to severe overfitting. Our LOO-CV results confirmed this: baseline RF scored R² = 0.076 (already lower than Ridge at 0.118), and the refined 3-feature RF dropped to R² = −0.250. A negative R² means the model is worse than simply predicting the average for every district. Ridge is definitively the right model here.

> *What does n_estimators = 200 mean?*  
> It sets the number of trees in the forest. More trees = more stable predictions but slower. 200 is a common default that gives reliable importance estimates without excessive compute time.

> *What is feature importance in RF?*  
> It measures how much each feature reduces prediction error (impurity) on average across all trees. Higher = that feature was more useful for splitting the data into accurate predictions.

---

### MultiOutputRegressor

**What it is:**  
A scikit-learn wrapper that applies any single-output regression model independently to each target variable. We used it to wrap `Ridge`, fitting one separate Ridge model per AGroup type (7 targets = 7 Ridge models).

**Why we used it:**  
Part c asks: can we predict how many of each specific AGroup type (loitering spots, dark spots, etc.) a district has? Each AGroup is a separate count, so we need a separate prediction for each. MultiOutputRegressor handles this automatically.

**Likely questions:**

> *Why not a single model that predicts all 7 at once?*  
> MultiOutputRegressor essentially does that from the user's perspective — one `.fit()` call. Internally it trains 7 independent models, which for Ridge is optimal since Ridge has no way to model correlations between outputs anyway.

> *Can you predict which AGroup a location belongs to?*  
> That is a classification problem (predicting a category, not a number). We modelled counts per district instead — how many spots of each type exist, not which category an individual spot belongs to.

---

## Evaluation Metrics

### R² (R-squared / Coefficient of Determination)

**What it is:**  
A number between −∞ and 1 that measures how much of the variance in the target variable is explained by the model.
- **R² = 1.0**: perfect prediction
- **R² = 0.0**: the model does no better than predicting the mean every time
- **R² < 0**: the model is actively worse than predicting the mean — it's fitting noise

Formula: `R² = 1 − (Σ residuals²) / (Σ (actual − mean)²)`

**Why we used it:**  
It is the standard way to report how much explanatory power a regression model has. It is also unit-free, making it easy to compare across different experiments.

**Likely questions:**

> *Our R² is only 0.151 — is that good?*  
> It depends on the domain. Predicting crime risk from only three demographic features, with 50 data points and no economic or geographic data, is a hard problem. R² of 0.15 means we explain 15% of the variance — modest but meaningful as a starting point. The baseline was 0.118; the refinement improved it by 28%. The 85% we can't explain points to missing variables (economic data, historical land use, etc.) documented in the improvement section.

> *Why are the Part c R² values negative?*  
> Negative R² means the model is worse than just guessing the district average count for every district. The demographic features carry essentially no signal about which specific type of crime risk spot a district will have more of. This is itself a finding: AGroup type distribution is driven by local physical factors (street layout, land use, proximity to certain venues) that demographics don't capture.

---

### RMSE (Root Mean Squared Error)

**What it is:**  
The square root of the average squared prediction error. It is in the same units as the target variable, making it directly interpretable.

`RMSE = √(Σ(actual − predicted)² / n)`

**Our values:**  
- Baseline Ridge: RMSE = 5.275 risk points per 10,000 residents
- Refined Ridge: RMSE = 5.175

The target (risk score per 10k) ranges from 2.0 to 38.2, with a mean of 6.1 and standard deviation of 5.7. An RMSE of ~5.2 means the typical prediction error is about one standard deviation of the target — so predictions are in the right ballpark but not precise.

**Likely questions:**

> *Which matters more, R² or RMSE?*  
> Both. R² tells you relative explanatory power (what fraction of variance you capture). RMSE tells you the practical prediction error in the same units as your outcome. We improved on both.

---

### Pearson Correlation (r)

**What it is:**  
A measure of linear relationship between two variables, ranging from −1 (perfect negative) to +1 (perfect positive). r = 0 means no linear relationship.

**Why we used it:**  
1. To find which individual features are most related to the risk score (feature-target correlation)
2. To detect multicollinearity between features (feature-feature correlation)

**Likely questions:**

> *Does correlation prove causation?*  
> No. A correlation tells us two variables move together but not why. For example, population density correlates with risk score (r = +0.47) — but density might be a proxy for historical urbanisation age, which is the actual driver.

> *What counts as a "high" correlation?*  
> As a rough guide: |r| > 0.5 is moderate, |r| > 0.7 is strong, |r| > 0.9 is very high. Our feature-feature correlations (up to r = +0.95) were extremely high, indicating near-redundant features.

---

## Statistical Tests

### ANOVA (Analysis of Variance)

**What it is:**  
ANOVA tests whether the **means** of three or more groups are significantly different from each other. Despite the name "analysis of variance," its goal is to compare means — it uses variance as the mechanism to do so.

**How it works:**  
The core idea is to compare two sources of variation:
- **Between-group variance:** how much do the group means differ from the overall mean? (signal)
- **Within-group variance:** how much do individual values vary within each group? (noise)

The test statistic is the **F-ratio:**

```
F = (variance between groups) / (variance within groups)
```

If the group means are genuinely different, the between-group variance will be large relative to the within-group noise, producing a large F. If the groups are all the same, F will be close to 1.

A large enough F gives a small p-value, meaning the observed difference is unlikely to be due to random chance alone.

**Example (simplified):**  
Suppose you have 3 groups of crime spots and measure the distance to the nearest temple in each group:

```
Group A: 200 m, 250 m, 300 m   → mean = 250 m (tight cluster)
Group B: 500 m, 550 m, 600 m   → mean = 550 m (tight cluster)
Group C: 900 m, 950 m, 1000 m  → mean = 950 m (tight cluster)
```

The group means differ a lot (250 vs 550 vs 950), and the within-group spread is small. F would be large → p-value small → we conclude the groups are different.

**Assumptions ANOVA requires:**
1. **Normality** — values within each group are approximately normally distributed
2. **Homoscedasticity** — all groups have roughly equal variance
3. **Independence** — observations are independent of each other

---

### Kruskal-Wallis Test

**What it is:**  
The non-parametric alternative to one-way ANOVA. It tests whether multiple groups come from the same distribution, but unlike ANOVA it makes **no assumptions about normality or equal variances**.

**How it works:**  
Instead of comparing raw values, Kruskal-Wallis works on **ranks**:

1. Take all observations from all groups and pool them together
2. Rank every observation from smallest (rank 1) to largest (rank N)
3. For each group, compute the average rank of its members
4. If the groups are all the same, average ranks should be similar across groups
5. The H statistic measures how spread out those group average ranks are, corrected for group sizes

The formula for H is:

```
H = [12 / (N(N+1))] × Σ [nᵢ × (R̄ᵢ − R̄)²]
```

Where:
- N = total number of observations across all groups
- nᵢ = number of observations in group i
- R̄ᵢ = mean rank of group i
- R̄ = overall mean rank = (N+1)/2

A large H means at least one group's ranks are systematically higher or lower than expected — indicating a genuine distributional difference.

H follows a chi-squared distribution, so p-values are looked up from chi-squared tables (with degrees of freedom = number of groups − 1).

**Concrete example using our data:**

We have 627 crime spots, each with a nearest-temple distance. We split them into 7 groups (one per AGroup type) and rank all 627 distances from 1 (closest to temple) to 627 (furthest).

If the groups were all the same, each group's average rank would be around 314 (the middle). What we actually see:

| AGroup | n | Mean distance (m) | Expected avg rank | Actual avg rank (approx) |
|--------|---|------------------|-------------------|--------------------------|
| Damaged structure | 9 | 474 | ~314 | much lower (ranks cluster near bottom) |
| Loitering | 52 | 746 | ~314 | below average |
| Abandoned | 63 | 1,404 | ~314 | much higher (ranks cluster near top) |

The Abandoned group pulls heavily toward high ranks; Damaged structure pulls toward low ranks. H = 28.3 is large enough that the probability of seeing this by chance is 0.01% (p = 0.0001).

---

### Why We Chose Kruskal-Wallis Instead of ANOVA

Three reasons made ANOVA inappropriate for our temple-distance analysis:

**1. The data is right-skewed, not normally distributed.**  
Most crime spots are close to a temple (Bangkok is densely covered), but a small number of spots — especially abandoned/dumping areas — are very far away. This creates a distribution with a long right tail:

```
Many spots                              Few spots
at short distance  ───────────────────►  at long distance
|███████████|███|█|                              ▲
                                            right tail
```

ANOVA's normality assumption is violated. Kruskal-Wallis makes no such assumption.

**2. Group sizes are very unequal.**  
| AGroup | Count |
|--------|-------|
| Dark/Isolated | 296 |
| Crime-prone | 116 |
| Crowded | 75 |
| Abandoned | 63 |
| Loitering | 52 |
| Being fixed | 16 |
| Damaged structure | 9 |

ANOVA becomes unreliable when group sizes differ this dramatically (ranging from 9 to 296). Kruskal-Wallis handles unequal group sizes naturally because it works on ranks across the entire pooled dataset.

**3. We care about the distribution, not just the mean.**  
ANOVA compares means. But two groups can have the same mean and very different shapes. Kruskal-Wallis tests whether the full distribution (not just the centre) differs — more appropriate when we are asking "do these groups behave differently overall?"

---

### Interpreting Our Result: H = 28.3, p = 0.0001

**H = 28.3** means the spread of group average ranks is much larger than we would expect if all groups were the same.

With 7 groups, our degrees of freedom = 6. A chi-squared value of 28.3 with df=6 corresponds to p = 0.0001. Since p < 0.05 (and in fact p < 0.001), we reject the null hypothesis that all seven AGroup types have the same nearest-temple distance distribution.

**What this tells us:**  
At least one AGroup type is systematically closer to or further from temples than the others. The descriptive statistics point clearly to **Abandoned/illegal dumping** (mean 1,404 m) as the outlier — roughly twice as far from temples as all other types.

**What it does NOT tell us:**  
Kruskal-Wallis is an omnibus test — it detects that *something* differs but doesn't specify which pairs. To know formally that "Abandoned differs from Loitering" requires a follow-up **Dunn test** (post-hoc pairwise comparisons with correction for multiple testing, e.g. Bonferroni or Benjamini-Hochberg). We did not run this because the descriptive gap (1,404 m vs 474–960 m for all other types) is visually unambiguous.

---

### ANOVA vs Kruskal-Wallis — Quick Reference

| Feature | ANOVA | Kruskal-Wallis |
|---------|-------|----------------|
| Assumes normality? | Yes | No |
| Assumes equal variance? | Yes | No |
| Works on | Raw values | Ranks |
| Compares | Group means | Group distributions |
| Test statistic | F | H (≈ chi-squared) |
| Sensitive to outliers? | Yes | Less so (ranks dampen extremes) |
| When to use | Data is approximately normal, groups similar size | Data is skewed, ordinal, or groups differ in size |
| Our case | ❌ Not appropriate | ✅ Correct choice |

Kruskal-Wallis is a statistical test we used to check whether the seven types of crime risk areas are located at meaningfully different distances from the nearest temple, or whether any difference we see is just random. Think of it like comparing seven groups and asking: are these groups genuinely different from each other, or could the gap have appeared by coincidence? We chose this particular test — instead of the more common ANOVA — because our distance data is skewed: most spots are fairly close to a temple, but a handful are very far away, which violates the assumptions ANOVA requires. Kruskal-Wallis works on the order of the values rather than the raw numbers, so it handles that kind of data more reliably. The result — p = 0.0001 — means there is only a 0.01% chance the differences we observed happened by random chance, so we can be very confident the groups genuinely behave differently, with abandoned and illegal dumping spots being notably further from temples than all other types.

---

## Data Preparation Concepts

### Standardization (StandardScaler)

**What it is:**  
Transforms each feature to have mean = 0 and standard deviation = 1:  
`z = (value − mean) / standard deviation`

**Why we used it:**  
Ridge regression penalizes large coefficients. Without standardization, a feature measured in large numbers (e.g., population density in thousands) would naturally have a small coefficient just because of its scale, while a feature measured in small decimals (e.g., birth rate ≈ 0.01) would have a large coefficient. This makes the Ridge penalty unfair. Standardization puts all features on the same scale so the penalty applies equally.

**Side benefit:** Standardized coefficients are directly comparable — the feature with the largest |coefficient| is the most influential, regardless of original units.

**Likely questions:**

> *Does StandardScaler change the data or lose information?*  
> No. It is a reversible linear transformation. No information is lost. The model can still learn the same relationships; coefficients are just expressed in units of standard deviations rather than original units.

---

### Per-Capita Rates

**What it is:**  
Dividing a count by population to remove the effect of district size. For example, `birth_rate = total_births / population`.

**Why we used it:**  
Larger districts naturally have more births, deaths, and migrants in absolute numbers. Without normalizing by population, we would just be measuring district size, not its character. Per-capita rates allow fair comparison across Bangkok's 50 very differently sized districts.

**The same logic applies to the risk score:** `risk_score_per_10k = weighted_spot_count / population × 10,000`. A district with 5 crime spots and 10,000 residents is riskier than one with 5 spots and 200,000 residents.

---

### Weighted Risk Score

**What it is:**  
Instead of counting all crime risk spots equally, each spot is multiplied by a severity weight based on its AGroup category. Weights were assigned by domain knowledge:

| Weight | AGroup |
|--------|--------|
| 5 | Loitering / Crime-prone |
| 4 | Dark spots / Abandoned areas |
| 3 | Crowded areas |
| 2 | Damaged structure |
| 1 | Area being fixed |

The district score is then: `Σ(count × weight) / population × 10,000`

**Likely questions:**

> *How did you decide the weights?*  
> Based on how directly each category signals active criminal risk. Loitering and crime-prone areas score 5 because they are explicitly associated with criminal activity. Areas being fixed (weight 1) are already being addressed and represent the lowest ongoing risk. These were agreed upon before running any models.

> *What if the weights were different?*  
> The weights are subjective. Different choices would produce different risk scores and potentially different model results. A sensitivity analysis (running the model with several weight schemes) would show how robust the findings are to this choice — this is noted as a future improvement.

---

## ML Pipeline Concepts

### Leave-One-Out Cross-Validation (LOO-CV)

**What it is:**  
A method for estimating how well a model generalises to unseen data. With n=50 districts:
1. Train the model on 49 districts
2. Predict for the 1 held-out district
3. Repeat 50 times (each district is held out once)
4. Compute R² across all 50 predictions

**Why we used it instead of standard k-fold CV:**  
At n=50, using k=5 folds means training on only 40 samples per fold — wasting 20% of already scarce data. LOO-CV trains on 49 samples every time, maximising use of the available data. The resulting R² is the most honest estimate of out-of-sample performance we can obtain with this dataset.

**Likely questions:**

> *Why do we need cross-validation at all?*  
> Without it, we would evaluate the model on the same data it was trained on. Models can memorise training data ("overfitting") and show artificially high accuracy that doesn't hold on new data. CV gives an honest estimate of real-world performance.

> *Isn't LOO-CV slow?*  
> For Ridge and small datasets, it runs in seconds. For the Random Forest with 200 trees × 50 iterations, it takes a minute or two — acceptable for this project.

---

### Multicollinearity

**What it is:**  
When two or more features in a model are highly correlated with each other, making it difficult for the model to separate their individual effects.

In our project, we found six pairs of features with |r| > 0.80, peaking at r = −0.947 between `birth_rate` and `net_migration_rate`. The root cause is that Bangkok's traditional districts (high births, high deaths, high outmigration) and modern districts (low births, net inflow) form a single gradient that nearly all six demographic features measure at once.

**Consequences:**
- Inflated and unstable coefficients (the model can't decide which correlated feature to "credit" for a prediction)
- Reduced cross-validation reliability at small n
- Contradictory-looking coefficients (e.g., birth_rate negative but death_rate negative too, even though they're positively correlated — the model partially cancels them)

**How we addressed it:**  
Reduced from 6 features to 3 by dropping the redundant member of each collinear pair. This improved Ridge LOO-CV R² from 0.118 to 0.151.

**Likely questions:**

> *Does Ridge handle multicollinearity?*  
> Partially. Ridge is more stable than OLS in the presence of collinearity because regularization prevents coefficients from exploding. But it does not eliminate the problem — collinear features still compete for explanatory weight, and removing redundant features explicitly gives cleaner, more interpretable coefficients.

> *Why not use PCA to fully remove collinearity?*  
> PCA would create perfectly uncorrelated components, but they are linear combinations of the original features with no direct interpretation. You lose the ability to say "birth rate has this effect on risk score." We preferred interpretable features over perfect orthogonality, noting that the one remaining correlation (birth_rate ↔ net_migration_rate, r = −0.95) is a known and documented structural property of the data.

---

### Residuals

**What it is:**  
The difference between the actual value and the model's predicted value for each data point:  
`residual = actual − predicted`

Positive residual: the model underpredicted (actual was higher than expected).  
Negative residual: the model overpredicted (actual was lower than expected).

**Why we plot them:**  
A good model should have residuals that look random — no clear pattern. If certain districts consistently have large residuals, it means there is systematic information the model is not capturing for those cases.

**Our key finding:**  
สัมพันธวงศ์ (Chinatown) had a residual of +28.5 in both the baseline and refined model — actual 38.2, predicted ~9.7. Its risk concentration is nearly 4× higher than demographics predict, pointing to place-specific factors (Chinatown street density, historical market infrastructure) that no demographic variable captures.

---

### Pipeline (sklearn)

**What it is:**  
A scikit-learn utility that chains multiple data-processing steps into a single object. Our pipeline was:  
`StandardScaler → Ridge Regression`

This ensures the scaler is fit only on training data in each LOO-CV fold and applied to the test fold using training-fold parameters — preventing **data leakage**, where test data information accidentally influences the model.

**Likely questions:**

> *What is data leakage?*  
> If we scaled all 50 districts first and then did LOO-CV, the held-out district's values would have influenced the mean and standard deviation used for scaling. This means the model indirectly "saw" test data during training, making CV results overly optimistic. The Pipeline prevents this by fitting the scaler fresh on each fold's training data.

---

### Nearest-Neighbour Distance (cdist)

**What it is:**  
`scipy.spatial.distance.cdist` computes pairwise distances between two sets of points. We used it to compute, for each of the 627 crime spots, the distance to each of the 460 Bangkok temples, then took the minimum (nearest temple).

Result: a 627×460 distance matrix, from which we extract the minimum per row.

Distance was computed in degrees (latitude/longitude) and converted to metres using the approximation 1° ≈ 111,000 m, which is accurate to within ~1% at Bangkok's latitude (~13.7°N).

**Likely questions:**

> *Is Euclidean distance accurate for geographic coordinates?*  
> For short distances within a city (< 50 km), the flat-Earth approximation in degrees works well. At Bangkok's latitude, 1° longitude ≈ 107,800 m (slightly less than 111 km due to the Earth's shape). For a rigorous analysis, the Haversine formula would be used. The small error (~3%) does not materially affect the Kruskal-Wallis result.

> *Did you account for roads or canals?*  
> No — this is straight-line (Euclidean) distance, not road-network distance. Actual walking or driving distance would differ, especially near canals or highways. This is noted as a limitation.
