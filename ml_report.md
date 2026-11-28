# Operation DEAD DROP — Machine Learning & Intel Fusion Report

## 1. Intel Reliability Classifier (`data/intel_history.csv`)
We evaluate 5 models using identical **Stratified 5-Fold Cross-Validation** (`N = 600`, `48.33%` accurate, 0 missing values). All preprocessing (`StandardScaler` on numeric/engineered features, `OneHotEncoder` on `source` and `claim`) is encapsulated inside `sklearn.pipeline.Pipeline` and fit strictly inside each training fold to prevent data leakage. Engineered row-wise features include `signal_freshness = signal / (age_hrs + 1)`, `corrob_x_signal`, `corrob_per_age`, `is_stale`, `log_age`, `dist_from_mp`, and `is_corroborated`.

| Model | 5-Fold ROC-AUC (95% Bootstrap CI) | PR-AUC | Brier Score | F1 (@0.50) | Acc (@0.50) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression (Selected)** | **0.8098** [0.778, 0.842] | **0.7777** | **0.1775** | **0.7370** | **0.7467** |
| RandomForest | 0.8052 [0.772, 0.841] | 0.7626 | 0.1815 | 0.7347 | 0.7400 |
| Calibrated_GBDT (Sigmoid) | 0.8023 [0.772, 0.836] | 0.7577 | 0.1823 | 0.7168 | 0.7300 |
| GradientBoosting | 0.7971 [0.765, 0.831] | 0.7594 | 0.1846 | 0.7235 | 0.7350 |
| **MLPClassifier (64, 32)** | 0.7567 [0.718, 0.794] | 0.7278 | 0.2044 | 0.6786 | 0.7000 |

**MLP vs. Classical Models:** On this 600-row low-dimensional tabular dataset, L2-regularized `LogisticRegression` outperforms `MLPClassifier` (+0.0531 ROC-AUC, -0.0269 Brier) because source credibility and freshness follow smooth log-linear trends without complex high-order interactions; the 2-layer MLP over-parameterizes `N=480` per training fold even with `alpha=0.5` and early stopping.

**Slice Calibration by Source (`LogisticRegression` OOF):** `SATELLITE` (N=170, true=0.700, mean_pred=0.689, AUC=0.717), `DRONE` (N=142, true=0.613, mean_pred=0.602, AUC=0.780), `SIGINT` (N=148, true=0.399, mean_pred=0.395, AUC=0.677), `INFORMANT` (N=140, true=0.179, mean_pred=0.190, AUC=0.758).

**Confusion Matrix (`LogisticRegression`):** At naive `tau = 0.50`: `[[235, 75], [77, 213]]`. At cost-optimal `tau* = 0.64`: false positives drop substantially (shown in `ml/plots/ml_classifier_evaluation.png`).

![Classifier ROC, Confusion Matrix, and Cost Threshold Curve](ml/plots/ml_classifier_evaluation.png)

---

## 2. Asymmetric Cost-Based Threshold Derivation
Under the mission cost matrix (`mine_hit = -50`, `file_missed = -30`, `detour_step = -1`), false positives (acting on fabricated intel) and false negatives (ignoring true intel) carry highly asymmetric penalties. By Bayes decision theory, accepting a claim minimizes expected cost iff:

$$\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$

- **Global Report Acceptance Sweep:** Using representative asymmetric weights ($C_{\text{FP}} = 25$ hazard/routing penalty vs. $C_{\text{FN}} = 10$ missed-lead penalty), analytical $\tau^* = 25 / 35 = 0.714$. Sweeping $\tau \in [0.05, 0.95]$ on OOF predictions achieves minimum expected cost **$3.608$/report at empirical $\tau^* = 0.64$**, an **18.1% cost reduction** versus naive $\tau = 0.50$ ($4.408$/report).
- **Claim-Specific Bayes Thresholds:**
  - `CLEAR` claim ($C_{\text{FP}}=50$ mine hit vs. $C_{\text{FN}}=3$ detour steps): $\tau^*_{\text{CLEAR}} = 50 / 53 = 0.943$ (never blindly trust `CLEAR` as hard fact).
  - `MINE` claim ($C_{\text{FP}}=3$ detour vs. $C_{\text{FN}}=50$ mine hit): $\tau^*_{\text{MINE}} = 3 / 53 = 0.057$ (even weak mine warnings raise soft prior risk).
  - `FILE` claim ($C_{\text{FP}}=5$ detour vs. $C_{\text{FN}}=30$ missed file): $\tau^*_{\text{FILE}} = 5 / 35 = 0.143$.

---

## 3. Spatial Clustering, Calibration Regression & Bayesian Fusion
1. **SIGINT Clustering (`sigint_pings.csv`):** Silhouette-tuned **DBSCAN** (`min_samples=3`, `eps` in `{0.7..1.5}`) + BIC-selected **GaussianMixture** separate dense signal hotspots from background clutter and snap KDE/GMM densities to the 8x8 `(row, col)` grid (`x=col, y=row`). On `map_A` and `map_B`, DBSCAN isolates the true file transmitter cluster (`(1, 8)` and `(8, 1)` respectively).
2. **Signal Strength Regression (`ping_calibration.csv`, N=200):** 5-Fold CV compares `LinearRegression` (**RMSE = 0.4744 cells**, MAE = 0.3856, **R² = 0.9729**), `Ridge` (RMSE = 0.4746, R² = 0.9729), and `Poly2_Ridge` (RMSE = 0.4822, R² = 0.9720). Predicting $\hat{d}_i$ on the 5 `listening_posts.csv` sensors and evaluating Gaussian grid-likelihood trilateration $\mathcal{L}(r,c) \propto \exp(-\sum_i (\|(r,c)-p_i\|_2 - \hat{d}_i)^2 / 2\sigma^2)$ places peak probability **0.887** directly on `(8,1)` in `map_B` (0.983 after fusing SIGINT + scored intel).
3. **Rule 1 (Sensors Beat Intel):** Live KB hard deductions override priors at every step (`mine_belief = 0.0/1.0`, eliminated `file_belief = 0.0`), and contradicted `intel_live.csv` reports are flagged and dropped.

![Calibration Regression and Spatial Trilateration + DBSCAN Fusion](ml/plots/ml_spatial_fusion.png)
