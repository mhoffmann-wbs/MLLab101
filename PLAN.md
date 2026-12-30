# MLLab101 – Implementation Plan

An interactive, bilingual (EN/DE) overview of machine learning, from features to neural networks. Every module lets you
**be the model** first: you fit it by hand, then the algorithm fits it, and a scoreboard compares the two. Each module
also shows scikit-learn code that mirrors the current state and can run in the browser. The app is hosted on GitHub Pages.

## Decisions

| Topic        | Decision                                                                                                                                                                                            |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Stack        | Same as the siblings: SvelteKit 3 (Svelte 5, TS), adapter-static, mdsvex, d3 for maths and Svelte for SVG, KaTeX, Pyodide worker. Scaffold copied from StatLab101                                   |
| Routing      | Prerendered `/{lang}/{chapter}/{module}`, e.g. `/de/regression/linear-regression`                                                                                                                   |
| Languages    | English and German, switchable on every page. The text never names a target audience                                                                                                                |
| Core idea    | Every module has a **You** mode (manual fit) and an **Algorithm** mode (fit, animated step by step where possible), plus a `Scoreboard` comparing both                                              |
| Module text  | Intuition → You mode → Algorithm mode → Try this → key formula → takeaway                                                                                                                           |
| ML engine    | Pure TS in `src/lib/ml/`. Manual and fitted parameters are scored by the same functions. Iterative fits return their path of states for animation                                                   |
| Ground truth | Vitest against scikit-learn/statsmodels fixtures (`scripts/gen_fixtures.py` → `src/lib/ml/__fixtures__/sklearn.json`). The TS engine is never the source of truth                                   |
| Neural nets  | Own tiny TS MLP/autograd (no TF.js), so every weight can be edited by hand and tested. Images: MNIST subset shrunk to 14×14, bundled                                                                |
| Data         | Neutral, seeded synthetic datasets in `src/lib/data/` (no NFL theme), rounded so Python snippets can embed them exactly                                                                             |
| Python       | scikit-learn snippets with the exact data shown. Run with Pyodide (lazy worker) and in a normal install                                                                                             |
| DL code      | Deep-learning modules (chapter 9): the runnable snippet uses NumPy (Pyodide). Next to it, PyTorch and Keras (TensorFlow) versions of the same model to copy and run locally; not run in the browser |
| Deploy       | GitHub Actions → GitHub Pages (base path `/MLLab101`)                                                                                                                                               |

Source of ideas: the Streamlit app `~/neural-net-playground`. Its catalog and `todos.md` list 24 pages and a Phase 6
wishlist. Port the _ideas and algorithms_, not the code structure.

## Chapters and modules

★ = not in the playground. _You mode_ says what you do by hand.

The chapters are grouped into parts (`parts` in `chapters.ts`), shown as headings on the start page and in the
navigation: _Foundations_ (1), _Supervised learning_ (2–4), _Unsupervised learning_ (5–6), _Forecasting_ (7), _Neural
networks_ (8–9), _Trust_ (10). Chapter 8 is titled "First networks" so it doesn't repeat its part's name. Deep learning
comes right after the first networks, and explainability closes the course. The former chapter `unsupervised` was
split into `clustering` and `dimensionality-reduction` (PCA, t-SNE), with new URLs (2026-12-29).

### 1 Data & features (`features`)

1. **Feature scaling.** _You:_ change the unit of one feature (m² ↔ cm²) and watch KNN neighbours and gradient descent change; then standardise.
2. **Distance measures ★.** _You:_ pick the 5 nearest flats to a query under Euclidean, Manhattan, Chebyshev, Minkowski (p) or cosine distance; the reach shape (circle, diamond, square, superellipse, wedge) runs through your farthest pick, scoreboard = total distance. _Algorithm:_ the shape grows until it holds 5 flats; LOO RMSE of 5-NN per measure.
3. **Encoding categories ★.** Three sections: ordinal (_You:_ choose the order of codes 0–3; algorithm tries all 24 orders), one-hot (_You:_ drag one line per district; least squares + dummy trap), target encoding (_You:_ smoothing m and in-sample vs. 5-fold; `TargetEncoder` defaults, test R²).
4. **Polynomial & interaction features ★.** _You:_ add x², x·z columns by hand so a straight-line model can fit a curve.
5. **Building new features ★** (Phase 21). _You:_ build columns like A − B, A / B or A · B from the raw inputs (keep or
   drop the raw columns) and watch a tree and a linear model refit; the regions are drawn in the raw (A, B) plane, so
   a split on A − B shows as a diagonal. _Algorithm:_ tries every pair and operator, ranked by 5-fold CV on the
   training rows; noise pairs that look good by luck. Examples: loan repayment (income − costs, a tree needs it, the
   logistic model gets it for free), delivery time (distance / speed, the linear model needs it), carpet prices
   (length · width), hotel bills (check-out − check-in, dates).
6. **Feature selection ★.** _You:_ toggle features on and off; watch train vs. validation score (one feature is pure noise).
7. **Data leakage ★.** _You:_ include a "future" feature and see the too-good score collapse on new data.

Backlog (more modules for the chapter):

- **Missing values & imputation ★.** _You:_ fill the gaps with the mean, the median, a group median or the nearest
  neighbours, with or without a "was missing" indicator; missingness that carries signal; imputing before the split
  as a leakage trap (`SimpleImputer`, `KNNImputer`, `IterativeImputer`, `add_indicator`).
- **Binning & transforms ★.** _You:_ drag bin edges, then `KBinsDiscretizer` (uniform, quantile, k-means); a log
  target for skewed prices.
- **Text features ★.** _You:_ build a bag-of-words table for a few short messages, then `CountVectorizer` and
  `TfidfVectorizer`; leads into Naive Bayes.
- **Pipelines & ColumnTransformer ★.** _You:_ put the steps in order; the wrong order leaks or breaks. Ties scaling,
  encoding, imputation and leakage together.

### 2 Regression (`regression`)

1. **Linear regression by hand ✅.** _You:_ drag the line (two handles) or set slope/intercept; squared errors drawn as squares. _Algorithm:_ gradient descent from your line, with an MSE curve.
2. **The loss surface ★.** _You:_ click a point on the MSE contour of (slope, intercept) and see its line; then follow gradient descent with different learning rates.
3. **Multiple regression.** _You:_ set two weights with sliders while a 3-D-ish plane or partial plots update.
4. **Polynomial regression & overfitting.** _You:_ pick the degree and drag individual coefficients; train vs. test error.
5. **Ridge & Lasso ★.** _You:_ drag the coefficient point inside the L2 circle / L1 diamond; coefficient paths over λ.

### 3 Classification (`classification`)

1. **Logistic regression.** _You:_ drag the decision boundary and the steepness; log-loss scoreboard; probability shading.
2. **K-nearest neighbours.** _You:_ place a new point and classify it by counting neighbours yourself before the vote is shown.
3. **Decision tree, you ask the questions.** _You:_ click a feature and drag a threshold for each split; Gini/entropy gain shown live; then compare with CART's choices.
4. **Random forest & boosting ★ (manual boosting).** _You:_ add residual stumps one by one; compare with a forest of bootstrapped trees.
5. **Support vector machine.** _You:_ drag the margin band to make it as wide as possible without errors; then the soft margin with C.
6. **Naive Bayes ★.** _You:_ multiply the per-feature probability bars to classify a message.

### 4 Model evaluation (`evaluation`)

0. **Baselines ★** (Phase 20). _You:_ one constant rent for every apartment (MSE/MAE), then one blind rule for every part (always good / always defective / coin / by share); _Algorithm:_ `DummyRegressor` averages the rents one by one, `DummyClassifier` counts the classes and picks the best rule per score; R² as the comparison with the mean, the quality model against the best rule.
1. **Confusion matrix & threshold ★.** _You:_ drag the threshold; the confusion matrix, precision/recall and the point on the ROC curve update.
2. **Train/test split & cross-validation.** _You:_ assign folds and step through them.
3. **Bias–variance ★.** _You:_ choose model complexity and resample the training data; learning curves.
4. **Hyperparameter search ★.** _You:_ pick grid cells yourself to find the best (C, γ) before the grid search fills the heatmap.

### 5 Clustering (`clustering`)

1. **K-Means.** _You:_ place the centroids and assign points; then step Assign/Update; inertia scoreboard; elbow.
2. **Judging clusters.** _You:_ paint your own grouping (1–10 clusters), drag points and whole groups, and watch
   inertia, silhouette, Calinski–Harabasz and Davies–Bouldin; try to beat K-Means (possible on silhouette and DB only);
   _Algorithm:_ K-Means at the same k (1–10) and the k each score prefers.
3. **DBSCAN.** _You:_ resize the ε circle and set min-samples; core/border/noise colouring; k-distance plot.
4. **Hierarchical clustering.** _You:_ merge the two closest clusters by clicking; then drag the dendrogram cut.
   Section _Top down_ (Phase 18): split groups with a line; bisecting K-Means.
5. **Gaussian mixtures.** _You:_ drag and stretch ellipses; then EM steps; log-likelihood scoreboard.
6. **Clustering playground.** Pick a shape (blobs, smiley, moons, rings, packed circles, density bars, stretched,
   uniform, your own drawing), add noise, compare six models side by side, then open one and fit it yourself.
7. **BIRCH ★** (Phase 19). _You:_ the first 40 lightning strikes stream in; put each into a summary (CF = N, LS, SS)
   or open a new one, radius ≤ T; scoreboard = number of summaries vs BIRCH's rule. _Algorithm:_ the CF tree grows and
   splits (B = 2, 3, 4, 50), then the global step (Ward on the centres). Section _Two thousand strikes in one pass_:
   threshold, stream order, growth curve of the summary count.

Backlog (more modules for the chapter):

- BIRCH next to mini-batch K-Means as "clustering large data"; "round summaries miss chains" (a chain of strikes along
  a squall line, with single linkage as the global step).

### 6 Dimensionality reduction (`dimensionality-reduction`)

1. **PCA.** _You:_ rotate the projection axis by hand and maximise the explained variance; reconstruction with k components; PCA in 3-D (aim two axes in an ellipsoid, Phase 17).
2. **t-SNE.** _You:_ arrange 24 colour swatches (default; points in RGB) or 24 handwritten digits so that each
   point's closest points on the map match its closest points in the original space (neighbour lists, force arrows,
   map size); _Algorithm:_ exact t-SNE from your map or a random
   start, early exaggeration visible in the KL curve; then all 600 digits, PCA vs t-SNE, perplexity 5/30/100.
3. **UMAP ★.** _You:_ untangle the neighbour graph of 24 digits (first 8 ones, fours, eights) by dragging; click a
   digit for ρ, σ, its directed weights and the union weights; n_neighbors 3–10, min_dist 0/0.1/0.25/0.5; score =
   fuzzy-set cross-entropy at the map's best size. _Algorithm:_ umap-learn's SGD from your map or a random start, every
   5th epoch, cross-entropy curve; scoreboard against the best of 5 random runs. Section "All 600 digits: UMAP next to
   t-SNE" (moved from the t-SNE module).

Backlog (more modules for the chapter):

- **Kernel PCA / MDS ★.** _You:_ place points so that the map distances match the table (classical MDS = PCA on
  distances); kernel PCA unrolls rings that linear PCA can't separate.
- **NMF ★.** Parts-based compression of the digits: non-negative components look like strokes, PCA's do not; topic
  view on word counts.

### 7 Time series (`time-series`)

1. **Decomposition ★.** _You:_ fit trend and seasonal parts by eye; the residual must look like noise.
2. **Baselines.** _You:_ choose naive / seasonal naive / mean / drift and compare errors on the test window.
3. **Exponential smoothing.** _You:_ α/β/γ sliders vs. fitted values.
4. **ARIMA.** _You:_ read ACF/PACF, difference the series, pick p/d/q.
5. **Prophet by hand.** _You:_
   - set the trend (drag changepoints);
   - add yearly/weekly Fourier terms one at a time, each with amplitude and phase sliders;
   - place holiday bumps.

   Then the algorithm fits the same additive model.

6. **Lag features & ML ★.** _You:_ tick lag/rolling/calendar features and see a tree model forecast recursively; leakage trap.
7. **Time series cross-validation.** Expanding vs. sliding window, fold by fold.

### 8 First networks (`neural-networks`)

1. **The perceptron.** _You:_ drag w₁, w₂, b; decision line and loss; then gradient descent from your weights.
2. **Activations & XOR ★.** _You:_ hand-tune a 2-2-1 network until it solves XOR; try different activations.
3. **Backpropagation step by step ★.** One forward and one backward pass on a tiny net, number by number.
4. **An MLP on digits.** Live training on sklearn digits; _You:_ draw a digit and inspect hidden units.
5. **Convolution by hand.** _You:_ edit a 3×3 kernel (edge, blur, sharpen presets) on a digit; ReLU and pooling.
6. **Optimisers ★.** SGD vs. momentum vs. Adam on the same loss surface.

### 9 Deep learning (`deep-learning`) ★

Picks up where chapter 8 stops: how deeper networks are trained and what they learn. Same TS engine (`nn.ts`), grown
by the layers it needs. Transfer learning and sequence models (LSTM, attention) stay out: they need pretrained weights
or are too heavy in pure TS, and belong in LLM_Explorer.

1. **Training curves ★.** _You:_ pick learning rate, batch size and number of epochs and predict the shape of the
   train/validation loss curves before training; then find where early stopping should cut. _Algorithm:_ the curves
   for a grid of settings side by side.
2. **Weight decay & dropout ★.** _You:_ set the penalty and the dropout rate on an overfitting net and close the gap
   between train and validation loss; watch which units are switched off in each step.
3. **Batch normalisation ★.** _You:_ normalise one layer's activations for a minibatch by hand (mean, spread, γ, β);
   then train a deeper net with and without it and compare the curves.
4. **A deeper CNN on digits ★.** Two conv layers with pooling, trained live; _You:_ inspect the feature maps of both
   layers for a digit you draw, and see which kernels the net learned.
5. **Embeddings ★.** _You:_ place a handful of categories on a 2-D map so that similar ones sit close; then a net with
   an embedding layer learns its own map from the data; nearest neighbours and distances compared.
6. **Autoencoder ★.** A digits autoencoder with a 2-D bottleneck; _You:_ drag a point through the latent space and
   watch the decoded digit change; reconstruction error per digit class.

### 10 Explainability & fairness (`explainability`) ★

Why did the model decide this, and is it fair? All modules explain a model fitted elsewhere in the app (mostly the
random forest) on one shared loan dataset, so the answers can be compared across modules.

1. **Permutation importance ★.** _You:_ rank the features by how much you think the model relies on them, then shuffle
   one column at a time and read off the score drop. _Algorithm:_ repeated shuffles with spread bars; next to it the
   forest's impurity importance, which ranks a high-cardinality noise feature too high.
2. **Partial dependence & ICE ★.** _You:_ sketch the curve "prediction vs. income" by dragging points before it is
   computed. _Algorithm:_ one ICE line per row (vary one feature, keep the rest), averaged into the PD curve. A
   correlated feature pair shows where PD averages over rows that cannot exist.
3. **Shapley values by hand ★.** _You:_ for one applicant and three features, add the features in an order of your
   choice and book each change of the prediction to the feature that caused it; a different order gives different
   shares. _Algorithm:_ the average over all 3! = 6 orders (exact Shapley values against a background sample), shown
   as a waterfall from the base value to the prediction; for a linear model they reduce to wⱼ(xⱼ − x̄ⱼ).
4. **Coefficients that mislead ★.** _You:_ read the "most important" feature off raw coefficients, then standardise
   and add a correlated twin: the coefficients shrink, swap sign or split the effect, while the predictions barely move.
5. **Fairness metrics ★.** _You:_ set one approval threshold, or one per group, on the loan scores and try to equalise
   approval rates (demographic parity), true positive rates (equal opportunity) and precision (predictive parity).
   With different base rates they cannot all hold at once. Dropping the group column does not help when a proxy
   feature (e.g. district) carries it.

## Phases

Each phase ends with a deployable state.

### Phase 0 – Scaffolding ✅ (2026-12-23)

- [x] Scaffold copied from StatLab101 (shell, i18n routing, theme, viz, ui, Python worker, scripts, CI) and rebranded
- [x] Seven ML chapters in `chapters.ts` with chapter tile art; glossary route dropped for now
- [x] `src/lib/ml/`: `rng.ts`, `linreg.ts` (`predict`, `mse`, `r2`, `fitOls`, `gradientDescent`), tested against scikit-learn fixtures
- [x] `Scoreboard` component and shared `fit.*` strings
- [x] Reference module _Linear regression by hand_ (regression chapter), You + Algorithm modes, Python panel
- [x] GitHub repo `mhoffmann-wbs/MLLab101`, Pages via GitHub Actions: https://mhoffmann-wbs.github.io/MLLab101/

### Phase 1 – ML core and shared viz ✅ (2026-12-23)

- [x] Common model shape `ModelSpec` (`loss`, `fit`, optional `path`) in `lib/ml/types.ts`; `linreg` implements it
- [x] Viz: `DecisionRegion` (class shading + boundary, binary and multi-class), `LossSurface` (log contours, path, pickable marker), grid helpers; all in `/dev/viz`
- [x] UI: `Stepper` + `PlayControls` (start/prev/play/next, scrubber, reduced motion); linear regression uses them
- [x] Datasets: `blobs`, `moons`, `seasonalSeries` (known trend/season/weekend/holidays), digits subset (60 per digit; MNIST at 14×14 since 2026-12-28, was sklearn 8×8)
- `TreeDiagram`, `NetworkDiagram` and `Dendrogram` moved to their chapters (Phases 3, 7 and 5): their shape depends on the tree, network and linkage engines.

### Phase 2 – Regression chapter (rest) ✅ (2026-12-23)

- [x] Engine: `linalg.ts` (QR least squares, solve), `linear.ts` (multi-feature OLS, ridge, lasso by coordinate descent, penalty paths, constrained fits, gradient descent), `poly.ts`; tested against scikit-learn
- [x] Datasets: `apartmentsWithDistance` (size, distance, rent; correlated features), `fuelConsumption` (U-shaped, train/test split)
- [x] Module _The loss surface_
- [x] Module _Multiple regression_
- [x] Module _Polynomial regression & overfitting_
- [x] Module _Ridge & Lasso_
- Polynomial degrees stop at 11: at 12, scikit-learn's least squares on 15 points becomes numerically unstable and no longer matches the TS engine.

### Phase 3 – Classification ✅ (2026-12-23)

- [x] Engine: `metrics.ts`, `logistic.ts` (Newton fit, gradient-descent path), `knn.ts`, `tree.ts` (CART, gini/entropy/squared error, hand-built trees, 2-D geometry), `ensemble.ts` (random forest, gradient boosting with hand-chosen stumps), `svm.ts` (libsvm-style SMO, linear and RBF kernels; reused in Phase 4), `naiveBayes.ts` (multinomial, Gaussian); tested against scikit-learn
- [x] Module _Logistic regression_
- [x] Module _K-nearest neighbours_
- [x] Module _Decision tree, you ask the questions_ (with `TreeDiagram`, now in `lib/viz`)
- [x] Module _Random forest & boosting_
- [x] Module _Support vector machine_
- [x] Module _Naive Bayes_
- At C ≥ 30, libsvm stops short of the optimum on the fixture data, so the SVM fixtures stop at C = 10 and the tests also require the TS objective to be at least as low as sklearn's.

### Phase 4 – Model evaluation ✅ (2026-12-23)

- [x] Engine: `evaluation.ts` (threshold counts and metrics, ROC/PR curves, AUC, average precision, threshold sweep, KFold/StratifiedKFold, learning curves, grid search, bias–variance decomposition, expected test MSE against a known truth); tested against scikit-learn
- [x] Datasets: `inspections` (defect scores, 80 good / 20 defective), `crescents` (moons train/test), `fuelSample` (resamples of the fuel curve)
- [x] Module _Confusion matrix & threshold_
- [x] Module _Train/test split & cross-validation_
- [x] Module _Bias–variance_ (degrees 0–7: at 8–9, fits on 15 cars explode at the edges)
- [x] Module _Hyperparameter search_

### Phase 5 – Unsupervised learning ✅ (2026-12-23)

- [x] Engine: `kmeans.ts` (Lloyd path, greedy k-means++, restarts, elbow, silhouette), `dbscan.ts` (core/border/noise, expansion events, k-distances), `hierarchical.ts` (single/complete/average/Ward linkage, cuts, dendrogram layout incl. partial merges), `gmm.ts` (full-covariance EM, ellipse ↔ covariance), `pca.ts` (Jacobi eigen-decomposition, transform, reconstruction); tested against scikit-learn/scipy
- [x] Viz: `Dendrogram` (scipy leaf order, colours below a draggable cut), in `/dev/viz`
- [x] Datasets (`clusters.ts`): `deliveryStops`, `pathFixes`, `villages`, `fishCatch`, `bodySizes`
- [x] Module _K-Means_
- [x] Module _DBSCAN_
- [x] Module _Hierarchical clustering_
- [x] Module _Gaussian mixtures_
- [x] Module _PCA_
- [x] a11y audit at zero in both themes (PythonPanel got an optional `label` for pages with two panels)
- K-Means beyond k = 4 on the fixture data has several local optima (sklearn's 20 restarts are not optimal either), so the elbow test matches exactly only up to k = 4.

### Phase 6 – Time series ✅ (2026-12-23)

- [x] Engine: `timeseries.ts` (classical decomposition, baselines, MAE/RMSE/MAPE/MASE, differencing, ACF/PACF, `timeSeriesSplit`), `ets.ts` (SES/Holt/Holt-Winters recursions, forecast, SSE fit), `arima.ts` (CSS fit, AIC/BIC with a shared conditioning length, order search, forecast), `additive.ts` (Prophet-style piecewise trend + Fourier + holidays, least squares), `lagFeatures.ts` (lags, rolling means, leaky rolling, calendar, recursive forecast), `optimize.ts` (Nelder–Mead); tested against statsmodels/scikit-learn/pandas
- [x] Datasets (`series.ts`): `bikeRentals` (monthly, known trend and season), `lakeLevel` (ARIMA(2,1,0)), `zooVisitors` (daily, two changepoints, weekend, holidays); `seasonalSeries` gained changepoints
- [x] Module _Decomposition_
- [x] Module _Baselines_
- [x] Module _Exponential smoothing_
- [x] Module _ARIMA_
- [x] Module _Prophet by hand_
- [x] Module _Lag features & ML_
- [x] Module _Time series cross-validation_
- [x] `related` links between the time-series modules; a11y audit at zero in both themes (Prophet panel titles are no longer `h4`, which skipped a heading level)
- At h = m, 2m, … statsmodels' Holt-Winters forecast uses the seasonal state from before the last update; the TS engine uses the textbook s_{n+h−m}, so the tests compare those steps with the textbook value.
- ARIMA is fitted by conditional sum of squares, not exact maximum likelihood: AR-only fits equal `AutoReg`, fits with MA terms are within 0.05 of statsmodels' MLE. The fit constrains the MA polynomial to be invertible (Schur–Cohn, roots ≥ 1/0.95 outside the unit circle); without it CSS drifts to θ≈1 and the order search picks overfitted models.

### Phase 7 – Neural networks ✅ (2026-12-23)

- [x] Engine: `nn.ts` (MLP with sklearn's weight layout, loss, backprop, Glorot init, full-batch/minibatch training path), `optimizers.ts` (SGD, momentum, Nesterov, Adam with sklearn's update rules), `perceptron.ts` (Rosenblatt rule = sklearn `Perceptron(shuffle=False)`), `conv.ts` (cross-correlation valid/same, ReLU, max pooling), `surfaces.ts` (ravine, banana); trajectories match sklearn to 1e-9 (fixed initial weights injected via `_init_coef`), gradients checked by finite differences
- [x] Datasets (`neural.ts`): `citrus` (limes vs lemons, separable), `stairwell` (XOR light switches); digits subset already bundled
- [x] Module _The perceptron_
- [x] Module _Activations & XOR_ (+ shared `NetworkDiagram` viz)
- [x] Module _Backpropagation step by step_
- [x] Module _An MLP on digits_
- [x] Module _Convolution by hand_
- [x] Module _Optimisers_
- [x] `related` links between the neural-network modules; a11y audit at zero in both themes (perceptron's panel title is no longer an `h4`)
- Live training on 480 digits (196-32-10, minibatches of 32) takes about 18–28 ms per epoch; the reference (α = 1) reaches 89.2 % on the 120 held-out digits after 40 epochs.
- On the tilted ravine Adam helps little (its per-coordinate steps don't align with the valley); momentum wins by orders of magnitude. Worth saying in the optimiser module.

### Phase 8 – Data & features ✅ (2026-12-23)

This chapter comes last because its modules reuse models from the other chapters.

- [x] Engine: `features.ts` (min-max scaling, KNN regression + leave-one-out, gradient descent on raw features and its largest stable learning rate, one-hot/ordinal encoding, `PolynomialFeatures` with sklearn's column order and names, CV MSE, greedy forward selection = `SequentialFeatureSelector`); `fitLinear` falls back to sklearn's minimum-norm solution for linearly dependent columns (one-hot without drop, binary w² = w); tested against scikit-learn
- [x] Datasets (`data/features.ts`): `flats` (size and distance move rent equally), `districtFlats` (four districts, premium in no name order), `bikeHours` (square term + weekend interaction), `listings` (5 real, 1 redundant, 3 noise features), `pastLoans`/`newLoans` (reminders exist only after the loan)
- [x] Module _Feature scaling_
  - [x] Section _Five scalers compared_ (added 2026-12-29): `ScalerGallery.svelte` shows StandardScaler, MinMaxScaler,
        RobustScaler, QuantileTransformer (uniform/normal) and PowerTransformer (Yeo–Johnson/Box–Cox) on skewed household
        incomes (`householdIncomes`, three removable extremes) as a transfer curve with input/output histograms, a followed
        value and dot rows of all five. Engine `scalers.ts` (numpy percentiles, `averaged_inverted_cdf` quantiles, AS 241
        normal ppf, Brent MLE for λ), fixtures `scalers`; glossary terms robust scaling, quantile transform, power transform
  - [x] Section _Scaling and clustering_ (added 2026-12-29, covers the K-Means "unscaled features" backlog item):
        `ScalingKMeans.svelte` clusters `placedFlats` (30 centre flats ≈ 1.5 km, 30 suburb ≈ 8 km, sizes uniform
        35–135 m²) with K-Means (k = 2) after multiplying the distance by s. In km K-Means splits by size (ARI −0.01),
        from s ≈ 7.37 by location (ARI 1); StandardScaler (8.35) and MinMaxScaler (10.6) are only just past the flip,
        which is structural (halving a uniform column removes 3/4 of its variance). Plot with the border between the
        centres, agreement-over-s chart; numbers match sklearn (test in `features.test.ts`)
- [x] Module _Encoding categories_
  - [x] Reworked into three sections (2026-12-29): _Ordinal_ (order only, codes fixed at 0–3; the algorithm steps
        through all 24 orders, tie broken towards a positive code weight), _One-hot_ (draggable level per district +
        shared slope vs. least squares; table, coefficients, drop-first), _Target encoding_ (`streetFlats`: 100 streets,
        120 train / 80 test, many singletons; smoothing m and in-sample vs. 5-fold vs. `TargetEncoder(smooth='auto',
cv=KFold(5))`, scored by test R²). Engine `fitTargetEncoder` / `targetEncode` / `targetEncodeCrossFit`,
        `oneHot(..., 'ignore')`, `permutations`; fixtures `features.target`, `features.onehotIgnore`; glossary term target
        encoding. Integer targets need `target_type="continuous"`; Pyodide's sklearn takes `cv=5, shuffle=False`, 1.9+
        wants `cv=KFold(5)`, so the snippet branches on the version
  - [x] Second example in the ordinal section, _Energy class_ (2026-12-29): ordered classes A–G with A and G rare
        (`energyFlats`, 40 train / 36 test). You: put the classes in order (`OrderChips`, scrambled start), scored by
        test RMSE; Algorithm: `OrdinalEncoder` A–G vs. one-hot. Engine `groupInfrequent` (min_frequency, fixture
        `features.infrequent`). Dividers (`---`, styled `hr` on the module page) between the sections
  - [x] Second example in the one-hot section, _Rare & new districts_ (2026-12-29): `rareDistrictFlats` (seed 4,
        8 districts, three rare in training, Newfield only in the test set; 37 train / 29 test). You: switch each
        district between its own column and "other"; Algorithm: `min_frequency` × `handle_unknown` (error shows the
        ValueError, ignore = zeros, infrequent_if_exist). Engine `fitOneHot`, fixture `features.infrequent.auto`.
        Test RMSE: all own 91.6, k=3 + ignore 84.6, k=3 + infrequent_if_exist 61.5
  - [x] Section _Cyclical features_ (2026-12-29): `Cyclical.svelte`, hour of day on `hourlyTemps` (36 training readings
        at random hours of three days, five hours without a reading; two full test days). You: drag the sin/cos weight
        arrow on a clock face (direction = warmest hour, length = swing) plus a level; Algorithm: least squares on raw
        hour (test RMSE 2.98, jumps 6.7 °C at midnight), one-hot (2.01, missing hours get the intercept 14.4 °C) and
        sin & cos (0.72, peak 14:59, ±5.1 °C); two days in a row show the midnight jump. Engine `cyclicalEncode`;
        numbers match sklearn (test in `features.test.ts`); glossary term cyclical encoding
  - [x] Section _Feature hashing_ (2026-12-29): `Hashing.svelte`, after target encoding, on the same street flats.
        Engine `murmurhash3_32` (UTF-8, signed, seeds), `hashBucket`, `featureHash` (`FeatureHasher(input_type="dict")`);
        fixture `hashing` (hashes and transforms bit-exact). All models `Ridge(alpha=3)` (one-hot then 0.651 instead of
        OLS 0.563). You: n_features 4…1024, alternate_sign; columns with their streets (test-only streets dashed, − for
        sign). Algorithm: best of the sweep. Test R² with sign: 4: 0.628, 16: 0.628, 128/256: 0.670, 1024: 0.649
        (= one-hot); without sign 0.58–0.63. "Which encoder when?" and glossary term
  - [x] Section _Trees without encoding: native categorical splits_ (2026-12-29): `NativeSplits.svelte`, after feature
        hashing, on new data `cityFlats` (12 districts, premiums alternate along the alphabet, 260 train / 130 test).
        New engine `hgb.ts` (`fitHgb`, `scanCategories`, `hgbStaged`, `splitCounts`): `HistGradientBoostingRegressor`
        with squared error, one bin per distinct value, float32 gradients, leaf-wise growth, categorical splits sorted
        by G / (H + 10), MIN_CAT_SUPPORT 10, scan from both ends to the middle; fixture `hgb` (first tree and staged
        predictions, incl. rare categories and l2) and the city R² values match sklearn to 4 decimals. You: send
        districts left/right, share of squared error removed (min_samples_leaf 20 noted). Algorithm: sort + 11 cuts;
        best 34.3 % = best of all 2047 groupings (ordinal codes 5.9 %, one-vs-rest 8.0 %). Part 2: 100 trees, 2/4/31
        leaves, test R² curves (31 leaves: native 0.937, one-hot 0.915, ordinal 0.864; stumps 0.939 / 0.774 / 0.626).
        DE uses German district names in the same alphabetical order. Glossary term native-categorical-split
- [x] Module _Polynomial & interaction features_
- [x] Module _Feature selection_
- [x] Module _Data leakage_
- [x] Module _Distance measures_ (added 2026-12-29): `knn.ts` gained `manhattan`, `chebyshev`, `minkowski(p)`,
      `cosineDistance` and `metricFn` (sklearn `metric=` names); `neighbors`/`knnRegress`/`knnRegressLoo` take an optional
      distance function; tested against `pairwise_distances` and LOO `KNeighborsRegressor` per metric. Uses
      `flats(36)`, not the feature-scaling draw (seed 31): on seed 31 cosine happens to have the lowest LOO error, while over
      200 draws it loses to Euclidean 96 % of the time (mean 137 € vs. 106 €); seed 36 is a typical draw.
- [x] `related` links within the chapter and to the modules it reuses; a11y audit at zero in both themes

### Phase 9 – Polish ✅ (2026-12-23)

- [x] Glossary (port from StatLab, 127 ML terms), landing page learning paths (7), `related` links for every module (3–4 each)
- [x] a11y audit at zero in both themes (94 pages), narrow-width pass (no horizontal overflow at 500 px on any module), README screenshots

### Phase 10 – Additional examples (in progress)

Work through the backlog below, one example per commit, as an "Example" switch inside the existing module. Done items
move here.

- [x] _Linear regression:_ an outlier at the edge of the size range (128 m², 600 €) that can be left out; it pulls the
      least-squares slope from 12.5 to 10.1 €/m². Sets the shared pattern: `t(lang, 'fit.example')` label, scenario text
      next to the switch, switching clears the fit; Legend gained a `ring` kind for excluded points
- [x] _Loss surface:_ gradient descent on the raw size (m²) next to the standardised one. Raw descent (learning rate
      in 10⁻⁵, stable up to 13.8) jumps to the valley floor and stalls: after 200 steps the intercept has moved 3 of
      755 €, curvature ratio about 82,000
- [x] _Multiple regression:_ "With building age" on a new dataset (`apartmentsWithAge`: old buildings near the centre).
      One partial-dependence panel per feature with partial residuals as dots; leaving age out weakens the distance
      weight from −37.9 to −20.5 €/km. Gradient descent needs 150 steps at η = 0.3 (diverges slowly at 0.5)
- [x] _Polynomial regression:_ "Fuel, 60 cars" (same generator, test MSE at degree 11 is 0.75 instead of 1.5·10⁷) and
      "Phone charging" (`phoneCharging`, saturating 100 − 95·e^(−t/30): degree 2 turns around at 94 min, best test
      MSE at degree 5). Fixed "13 free coefficients" → 12 in the text
- [x] _Ridge & Lasso:_ "Five features" (`apartmentsWithExtras`: size, distance, rooms, floor and an irrelevant house
      number). One slider per weight and a bar chart instead of the map; as the lasso budget shrinks it drops house
      number (453), floor (421), distance (~200) and rooms (~120), size last. Ridge keeps all five and lifts rooms above
      its least-squares weight (83 vs 38.5 at budget 250)
- [x] _Logistic regression:_ "Three varieties" (`leaves3`, 45 leaves). New `lib/ml/softmax.ts` (multinomial
      logistic regression: Newton fit, centred like sklearn, gradient-descent path; fixtures for C = ∞, 1, 0.05). In
      the You mode you drag one centre per class: z_k = s·(c_k·x − ‖c_k‖²/2) gives nearest-centre regions and covers
      every linear softmax model. Readout table of the centred scores; softmax formula and glossary link
- [x] _K-nearest neighbours:_ "Wing & weight" (`weighedBirds`: wing in cm, weight in g, weight spreads about 14×
      as much). Raw/standardised switch; on raw units the neighbourhood is a flat band and the regions horizontal
      stripes, leave-one-out at k = 5 is 65 % raw vs 96 % standardised (scaler refitted per fold, like a pipeline;
      `knnLeaveOneOut(..., { scaled })`, fixtures `knnUnits`). Raw k-NN misses 3 of the 9 new birds, so you can beat
      it; the scoreboard then says so
- [x] _Decision tree:_ "Photo prints" (`printsTrain`/`printsTest`: width and height in cm, portrait when taller than
      wide, so the true boundary is the diagonal). Dashed diagonal in the plot; full CART builds a staircase of 9 leaves,
      100 % train vs 88.8 % test, and the readout says why. The Python variant adds the column height − width, on which a
      stump gets every test print right. Text gains a section on diagonal boundaries
- [x] _Random forest & boosting:_ "Temperature curve" (`tempsTrain`/`tempsTest`: 30 + 40 readings over a day, one per
      48-minute slot, true curve 12 + 7·sin). Squared-error boosting with residuals as vertical bars and the model as a
      step line (dashed: with the next stump); η = 0.3 has its lowest test MSE after 36 stumps (1.57, 1.79 at 50). The
      Forest part becomes a regression forest (`forestRegress`): one deep tree tests at 3.01, 25 trees at 2.12, depth 3
      at 1.49. Python variant with the regressors; text gains a section on boosting a curve
- [x] _Support vector machine:_ "Moons (RBF kernel)" on the hyperparameter-search crescents (80 train, 100 test).
      Sliders for γ (0.01–100) and C (0.1–100), shaded regions with dashed margin lines f = ±1 and circled support
      vectors; the scoreboard compares test accuracy with the best γ at your C (flagged as peeking at the test set).
      Algorithm mode sweeps γ in 25 steps with train/test and support-vector curves. At C = 1: γ = 0.1 → 88/81 %, 42 SVs;
      γ ≈ 1.5 → 94/89 %, 34 SVs; γ = 100 → 100/79 %, 79 SVs. RBF fixtures gain γ = 0.01, 100 and C = 100 cases; text
      gains a kernel-trick section
- [x] _Naive Bayes:_ "Shells (measurements)" (`shellsTrain`/`shellsTest`: length and width in mm, 25 + 20 per kind,
      strongly correlated within a kind). You drag one centre and two spread handles per kind; the bells sit on the
      margins, their product as upright ellipses. Scoreboard: mean −log density of the training shells (new
      `gaussianNLL`, minimised by the fit: 6.54). Algorithm steps: prior → length (68 %) → width (96 % train, 90 % test)
      → the tilt: new `fitQDA`/`qdaProba` (full covariance, sklearn ≥ 1.10 divides by n) gets 100 %/100 %; naive Bayes
      misses small cockles. Fixtures `nbShells`; glossary term "Gaussian naive Bayes"
- [x] _Confusion matrix & threshold:_ a fourth goal "Cost" with a slider for how many false alarms one missed defect
      is worth (1–20, default 10; new `misclassificationCost`). At 10 the cheapest threshold is the start value 0.50
      (5 false alarms + 1 miss = 15), F1's best 0.57 costs 32; at 20 it drops to 0.41 (all defects, 15 alarms). The
      precision–recall curve sits next to the ROC curve, with the share of defects as baseline and AP = 0.92 (traced in
      the sweep too). Python variant with argmin for cost and both curves; glossary terms for the PR curve/AP and
      misclassification cost
- [x] _Cross-validation:_ "Choosing the degree" (same 30 cars, degree 1–12, new `validationCurve` in `evaluation.ts`
      with fixtures `cvDegree` against sklearn's `validation_curve`). You pick the degree from one split's validation
      curve; the scoreboard compares true errors with 5-fold CV's pick (degree 2, 0.129). The second random split
      already picks degree 12 (true error 2.67); over 200 splits a single split picks degree 2 only 47 % of the time.
      Algorithm mode sweeps the degree with K = 5/10/30 (fold errors as dots, all pick 2). Glossary term
      "Validation curve"
- [x] _Bias–variance:_ "Fast charging (corner)" (`fastChargeSample`: straight to 80 % in 40 min, then
      100 − 20·e^(−(t−40)/20), noise sd 2, 15 readings per set). The smooth saturating curve was dropped: its bias² is
      0.6 at degree 3 and practically gone at 4, while the corner keeps it at 8–14 from degree 3 on (20 sets). Best
      degree 3: 8.2 bias² + 8.3 variance + 4 noise = 20.5. At degree 2 the learning curve levels off near 17, far above
      the noise line. The simulation now takes a `World` (truth, noise, domains, sampler) per example; the Python
      template likewise
- [x] _Hyperparameter search:_ "Random search" with the grid's budget (20 machines) in the same box (C 0.1–100,
      γ 0.1–10, log-uniform; new `randomSearchCandidates` and `hitProbability` in `evaluation.ts`, shared CV/refit cache
      in the module's `search.ts`). You move a cross and try 5 points; Algorithm mode draws 20 (seed 12, "New draw")
      next to the grid cells, with a γ projection (grid 5 distinct values, random 20) and, at the end, the CV landscape
      (24 × 24, computed one row per frame). The landscape is flat: seed 12 ties the grid at 0.938 (test 0.89 vs 0.88);
      16 % of the box reaches 0.925, so 1 − 0.84²⁰ = 97 %. Python reproduces the draws with GridSearchCV over single
      points (RandomizedSearchCV in a comment). Glossary term "Random search"
- [x] _K-Means:_ "Two long streets" (`streetStops`: 2 × 25 stops along parallel streets 8 km long, 2.4 km apart).
      Depots on the streets give an adjusted Rand index of 1 but inertia ≥ 233.5; the lowest inertia (133.10, needs 50
      restarts, 20 stop at 133.21) cuts both streets west/east, ARI ≈ 0. New `fitGmmRestarts` / `randomDataStart` in
      `gmm.ts` (sklearn's `random_from_data`): 10 starts find the streets (log-likelihood −2.796 vs −3.667 from the
      k-means start, matching sklearn), drawn as 2σ ellipses. Best fit and elbow now use 50 restarts in both examples
      (town elbow at k = 7: 41.9 → 40.5). Glossary term "Adjusted Rand index"
- [x] _K-Means:_ "Town and village" (`townVillageStops`: a town of 60 stops, sd 1.2 km, and a village of 12, sd
      0.3 km, 3.7 km apart; `placeOf`). Depots at the two true centres already give 6 town stops to the village (ARI
      0.65, inertia 163.0); Lloyd moves the village depot west and the best fit (153.53, matches sklearn) serves 8 town
      stops (ARI 0.56). The Gaussian mixture finds both places exactly (weights 0.83/0.17, −3.125, from either start).
      ARI and the mixture button now follow a per-example `truth`; a note counts the town stops at the village depot
- [x] _DBSCAN:_ "Different densities" (`densityFixes`: playground and café terrace, 25 fixes each with sd 50 m and
      320 m apart, a meadow of 40 fixes with sd 350 m, 8 strays). Scoreboard against the best single ε at your
      minimum, plus an agreement-over-ε chart. Best over all ε and minimums: ARI 0.85 (ε 0.06–0.11, the meadow is
      all noise); the pair merges from ε 0.17, the meadow is whole only from 0.37 (0.72). sklearn's
      `HDBSCAN(min_cluster_size=5)` finds all three (ARI 0.98, 9 noise). Glossary term "HDBSCAN"
- [x] _DBSCAN:_ HDBSCAN in Algorithm mode (switch DBSCAN / HDBSCAN, kept across examples; min. samples doubles as
      min_cluster_size). New engine `hdbscan.ts` in sklearn's steps (core distance, Prim MST on mutual reachability,
      single linkage, condensed tree, stability, excess of mass); MST edges are ordered with a port of numpy's unstable
      default argsort (`numpyArgsort`), so tied edge lengths resolve as in sklearn: labels match sklearn 1.10 and
      Pyodide's sklearn 1.8 exactly for every minimum 2–10 on both examples. The sweep lowers ε over 60 log-spaced
      levels (map: clusters at that level, MST edges ≤ ε, fallen-out fixes as crosses) beside the growing condensed
      tree (`CondensedTree.svelte`, log ε axis, your ε dashed); the last step selects and labels the kept clusters
      with their stability. Section "HDBSCAN: every ε at once", formulas for mutual reachability and stability.
      Glossary terms "Mutual reachability distance", "Condensed tree"
- [x] _DBSCAN:_ OPTICS in Algorithm mode (DBSCAN / OPTICS / HDBSCAN). New engine `optics.ts`: ordering, reachability
      and predecessors as sklearn's `compute_optics_graph` (minkowski distance √Σ(x−y)², rounding to 15 decimals,
      first index on ties), `opticsCut` (= `cluster_optics_dbscan`) and `opticsXi` (= `cluster_optics_xi` with
      predecessor correction, hierarchy and labels); all match sklearn and Pyodide exactly (min 2–10, ten ξ values,
      both examples). The walk adds one bar per step to the reachability plot (`ReachabilityPlot.svelte`) with a line
      to each fix's predecessor on the map; at the end, clusters from "steepness ξ" (slider, ξ hierarchy as brackets)
      or "cut at your ε". Densities: ξ 0.05 gives 7 clusters (ARI 0.17), the best cut 0.85, ξ finds all three only
      with min 9–10 (0.94/0.95). Section "OPTICS: one ordering for every ε", reachability formula, glossary "OPTICS"
- [x] _Hierarchical clustering:_ "Three settlements" (`settlementHouses`: a river village of 14 houses on an 8.5 km
      arc, a town of 16, a hamlet of 8, two lone farms). In You the algorithm builds the tree for your linkage and you
      drag the cut (scoreboard: adjusted Rand index against the best linkage and cut, 1). Algorithm grows all four trees
      side by side (2 × 2) and cuts them into 2–6 clusters. At k = 3: single 0.63 (town and hamlet merge at 2.41 km,
      before the farms at 2.62/2.96, so no cut finds them), complete 0.68 (the river is split, its halves join town and
      hamlet), average and Ward 1. Matches scipy (test pins the ARIs and top heights); Python loops over the four
      linkages. Sub-component `Settlements.svelte`
- [x] _Gaussian mixtures:_ "How many species?" (`riverSurvey`: 125 fish of four species, three slim and tilted, one
      round). EM fits what you choose: k 1–6 and the covariance type (spherical, diag, tied, full; new `CovType` option
      in `mStep`/`emPath`/`fitGmm`, `nParameters`, `bic`, `fitGmmBest` = best of 10 k-means starts; fixtures
      `gmmTypes`). Readout splits BIC into misfit + parameters × ln n; a BIC-over-k chart collects your tries, and
      Algorithm fits all 24 choices (computed in the background after mounting). Full k = 4 wins: 1247.0 + 111.1 =
      1358.0, ARI 1 (k = 3: 1376.0, k = 5: 1375.4); spherical, diag and tied still fall at k = 6 (spherical k = 6 has the
      same 23 parameters, misfit 1356.4). Python needs `tol=1e-6`: with sklearn's default tolerance full k = 3 stops at
      1415.9. Sub-component `Survey.svelte`; glossary term "Covariance type"
- [x] _PCA:_ "Different units" (`heightWeight`: 40 people, height in whole cm, weight in kg, r = 0.66). A units
      switch (m, kg / cm, kg / mm, kg / standardised) redraws the equal-scaled plot: in metres the cloud is a vertical
      stripe and PC1 is weight (89.7°, keeps 100.0 % but only 43 % of height = r²), in mm it is height (4.8°), cm gives
      54.5°, standardised 45° (83 % of each). The plot window is a square around the data that never goes below 0 in
      raw units; the handle flips to whichever side of the mean stays inside. Algorithm mode adds a table of PC1's
      angle and the share of each feature it keeps (loading² · λ₁ / Var) for all four choices. Test pins sklearn's PC1
      for each; glossary "Standardisation" now also points here
- [x] _Decomposition:_ "Growing season" (`bikeRentalsGrowing`: trend 15 + 0.6·t, season 42 % of the trend in July,
      additive noise sd 2.5). A Model switch (additive / multiplicative) in both modes; in the multiplicative model your
      twelve dots are % of the trend. `decompose(y, period, 'multiplicative')` matches `seasonal_decompose` (new fixture).
      Both models are scored by series − fit in thousands. The additive split does not leave a funnel but an hourglass:
      its July (+18) is too big early and too small late, mean summer residual −6.7 in 2017–19, +6.9 in 2022–24, lag-12
      autocorrelation 0.40; the funnel is in step 2 (detrended July dots spread out). Multiplicative: MSE 25.3 → 6.3
      (noise variance 6.25), July +47 % (true 42 %). The log-y route is only a comment in Python: with additive noise
      and small early values it bends the season (July +55 %)
- [x] _Forecast baselines:_ "Bakery, daily" (`bakeryLoaves`: 12 weeks from Monday 2 September 2024, a level that
      wanders as a random walk with step sd 3, a fixed weekday pattern with Saturday as market day, noise sd 2; test
      window the last 14 days, m = 7, so the seasonal naive repeats last week twice). Seasonal naive MAE 5.7 (MASE
      0.73); naive copies a Sunday (22.4), mean 24.5, drift 23.2. Averaging old weeks lags the level: last 2 weeks 8.1,
      last 4 weeks 12.0 (the Python variant prints the four-week average). Over 2000 seeds of the generator it wins
      only 53–58 % against those averages, so seed 108 was picked to show the wandering-level case. The simulation now
      builds a `world` per example; weekly date ticks, every second Monday on narrow charts. New fixture
      `baselinesWeekly` (h = 14 > m = 7)
- [x] _Exponential smoothing:_ "Growing season" (`bikeRentalsGrowing`, as in decomposition) with Holt-Winters + and
      Holt-Winters ×. `ets.ts` gains a multiplicative season (`EtsInit.seasonType`, fixture `holtWintersMul`) and
      `etsHeuristicInitSm`, statsmodels' heuristic start states (centred 2×12 MA over five years; fixtures
      `etsHeuristic`); `fitEts` now starts Nelder–Mead from the 3^d grid of 0.1/0.5/0.9 (one start per value missed
      the additive optimum on this series; steady-example fits unchanged). Additive: α = 1, β = γ = 0, SSE 1405, the
      season frozen at July +14.4 thousand, 2024 July forecast 71 vs 96, test MAE 15.0. Multiplicative: α 0.14,
      β 0.08, γ 0.11, SSE 687, July ×1.47 (truth 1.42), test MAE 4.2. Readout of July's final seasonal state;
      Python uses `seasonal="mul"`. The damped trend stays in the backlog
- [x] _ARIMA:_ "Parcels (MA)" (`parcelShipments`: 500 + ε_t − 0.6 ε_{t−1}, ε ~ N(0, 30²), seed 160, whole
      parcels). At d = 0 the ACF cuts off after lag 1 (−0.45, then −0.04) and the PACF fades (−0.45, −0.29, −0.19);
      BIC and AIC pick ARIMA(0,0,1), θ −0.618 (statsmodels −0.620), BIC 1512.8 vs 1522.5 for the AR(3) the PACF
      suggests. d = 1 over-differences: lag-1 ACF −0.63, the app's θ stops at the −0.95 margin (statsmodels −0.999),
      search picks ARIMA(3,1,1). Forecast is the mean from day 162 on, so test MAE barely moves (26.9 vs 27.3).
      Per-example `World` (series, truth at its d); residual check now also requires lags 1–2 inside the band (the
      mean-only model had one stem at −0.44 and passed). Fixture `arimaMa1`; glossary term "Over-differencing"
- [x] _Prophet by hand:_ "Automatic changepoints" on the zoo series, last 90 days held out. Prophet's 25 candidates
      over the first 80 % (`changepointCandidates`), slope changes shrunk by an L1 penalty only on them
      (`changepointLasso`: free columns partialled out, Gram-form coordinate descent `gramLasso`; fixture
      `changepointLasso` against sklearn's Lasso with the free columns scaled by 1e4). The slider is Prophet's prior
      scale τ (0.001–0.5, grid 0.05·10^(k/20)), turned into α = σ²T/(n·yMax·τ) (`priorScaleToAlpha`). Score: RMSE of the
      fitted against the true trend (`zooTrueTrend`), best τ ≈ 0.11 (0.42). τ = 0.5: 10 active, 1.09; default 0.05:
      days 385 (+20.3/yr, true +21.9 at 400) and 771 + 803 (−25.1, true −29.2 at 800), 0.46, forecast MSE 19.4; τ = 0.001:
      only day 385, 3.17, forecast MSE 61. Real Prophet 1.6 (checked in a scratch venv) gives the same totals but spreads
      each bend over neighbouring candidates (L-BFGS, no exact zeros). Algorithm sweeps τ loose → tight with a
      trend-error curve. Sub-component `AutoChangepoints.svelte`, helper `auto.ts` (+ test); Python reproduces the fit
      with Frisch–Waugh + `Lasso`. Glossary term "Changepoint prior scale"
- [x] _Lag features & ML:_ "Direct (one model per day)" on the zoo series (linear models only). New
      `buildDirectFeatures` / `directForecast` in `lagFeatures.ts` (`featureRow` takes the calendar day separately: lags
      from the origin, calendar of the target day; fixtures `lagFeatures.direct` against sklearn). You choose the
      features and see your recursive forecast; Algorithm fits the 28 direct models one horizon at a time (start step,
      weights of model h, scoreboard over days 1–h). Error-by-horizon backtest: both fitted on 2023–2024, 49 weekly
      origins in 2025 (`horizonErrors`). Lag 1 + weekend: one-step weight 0.88 (0.88²⁸ ≈ 3 % of the level left), test
      MAE 7.75 recursive vs 4.68 direct, backtest 24.5 vs 8.7; lag 1 + lag 7: recursive wins (6.6 vs 10.3, lag 7 matches
      the target's weekday only at h = 1, 8, 15, 22); lag 7 + roll 7 + weekend: a tie (5.1 vs 5.2). Sub-component
      `DirectForecast.svelte`; glossary term "Direct forecast"
- [x] _Time series cross-validation:_ "Next week's total (gap)" (`farmShopBoxes`: 364 days of 2024, built like the
      bakery series, seed 99). One row per day: features = totals of the last 7 days and the 7 before, target = total
      of the next 7 days, so neighbouring rows share 6 target days (new `forwardTotalRows`, `timeSeriesCv`,
      `targetOverlap` in `timeseries.ts`; fixture `gapCv` against sklearn). Recent average (mean of the last 5
      training targets) vs linear model. A cut diagram shows each row's 7 target days; without a gap the last 6
      training rows hold 21 daily values from after the first test forecast. Default split: recent average 14.1 vs
      56.2 in real use (weekly refit on complete targets = gap 6); linear 22.3 vs 21.7. 8 weekly folds: gap 0 picks
      the recent average (43.8 vs 54.2), gap 6 the linear model (88.0 vs 55.3; identical to real use, pinned in
      `gap.test.ts`), and the recent average keeps rising beyond 6. Sub-component `WeeklyTotals.svelte`, helper
      `gap.ts`; glossary term "Gap (time series cross-validation)"
- [x] _The perceptron:_ "Weight (g)" (`citrusGrams`: 12 limes around 65 g, 12 lemons around 125 g, yellowness as
      before; weight sd 40 g vs 1.9, mean 94 g). A Features switch (raw / standardised) keeps your line where it is (it
      is stored in standardised units) and changes only the numbers the neuron sees; sliders and neuron follow the
      units. From the default line (vertical through 94 g, η = 0.1) the first update sends w₁ from 0.025 to 8.6 and b
      by 0.1, so the line jumps to 0.3 g; the raw rule's last update comes in epoch 3,202 (10,249 updates), the
      standardised one in epoch 2 (2 updates); at η = 0.01 raw needs only 33 epochs (the start's bias still counts).
      Runs over 100 epochs play back compressed (every visit in the first and last two epochs, epoch ends in between,
      about 10 % apart). Text gains the (R/γ)² update bound (R 161 raw vs 2.2). Fixture `perceptronUnits` (epochs and
      final weights against sklearn, raw and standardised); Python counts the epochs with the rule in plain Python and
      checks the weights with `Perceptron`. Glossary "Standardisation" now also points here
- [x] _Activations & XOR:_ "Sprinkler (circle)" (`sprinklerTrain`/`sprinklerTest`: 100 + 200 soil sensors on a
      10 × 10 m lawn, wet inside a circle of radius 3.5 m, 43 % of the training sensors). Slider for 1–6 hidden units.
      You drag one line per unit (two handles, an arrow to the wet side); your units are steep sigmoids (4/m) and the
      output an AND (8 per unit, bias −8(k − ½)), so it is a real `Mlp` (`handNet`). Best regular polygons: 70, 84, 92,
      98, 99, 100 of 100 for k = 1–6; the hexagon also gets 199/200 new sensors. Algorithm trains k units from six
      seeded Glorot starts (Adam 0.1, full batch, 500 epochs; sigmoid/tanh/ReLU) and collects train/test accuracy in a
      units chart (36 runs, one per frame, cached in `circle.ts`). tanh: 56–67 % with one unit, 82–85 % with two, 99 %
      from three; start 6 at k = 3 sticks at a band (84 %), ReLU start 1 at k = 3 loses a dead unit (83 %). On new
      sensors the algorithm stays at 82–94 %. Python copies the app's start through `_init_coef` and matches the
      counts exactly. Sub-component `CircleSquare.svelte` (+ `circle.test.ts`); glossary term "Dead ReLU"
- [x] _Backpropagation:_ "Deeper chain (2-2-2-1)" on the same example (15 parameters: w, u, v and biases b, d, c),
      with a hidden-activation switch (sigmoid / ReLU; the output stays sigmoid + log loss). The simulation now builds
      the walkthrough from the layer sizes (`spec.ts`: flat parameter order like sklearn, `chainSteps`, `gradStep`;
      the 2-2-1 text is unchanged), 11 steps with a sum over both paths in the first hidden layer's δ. A
      gradient-size-by-layer table (mean |∂L/∂w|, your estimates next to backprop) and a shared loss axis in the chain
      example, so w₁₁'s curve is flat. Sigmoid: 0.33 / 0.050 / 0.010 (15 %, 3.1 % of the output layer's; a 0.5 nudge
      of w₁₁ moves the loss by 0.003); ReLU with all four units active: 47 %, 38 %. Fixture `backpropChain` from
      sklearn's `_backprop`; Python variant checks against it. Text gains a vanishing-gradient section; glossary term
      "Vanishing gradient"
- [x] _MLP on digits:_ "Shifted test digits": the 120 test digits move one pixel (right, left, down, up in turn,
      `shift.ts`). The reference net drops from 89.2 % to 59.2 % (14×14 data); in You mode a "Training digits" switch adds four
      shifted copies (2400 rows, data augmentation): 16 units / 30 epochs 55.8 → 79.2 %, 32 units 82.5 %, at a cost of
      a few points on the digits as scanned. Your run now trains in a Web Worker, one epoch per request (pause works
      between epochs; ~230 ms per augmented epoch), which also removed the growing main-thread long tasks of the old
      rAF loop. Accuracy chart gains a third line (as scanned); Python variant reproduces the app exactly; glossary
      term "Data augmentation"
- [x] _All digit modules:_ the shared digits are now 600 MNIST digits shrunk to 14×14 (`scripts/gen_digits.py`,
      0–16 per pixel) instead of sklearn's 8×8. Snippets load the same table from the site
      (`static/data/digits14.csv`, `lib/python/digits.ts`); a shared soft-brush `DrawPad` (`lib/ui`). MLP reference
      uses α = 1 (clean stroke-like weight pictures, 89.2 %); CNN 14→7→3 maps; all quoted numbers re-measured
- [x] _Convolution:_ "Both edges (two kernels)": target |Sobel x ⋆ image|, two kernels each through ReLU and added
      (`sumOfRelus`, `sumOfRelusGradient`, `sumOfRelusPath` in `conv.ts`, checked against a scipy fixture that writes
      the gradient as a correlation with the masked error map). One kernel stays at ≈ 1.90 (least squares 1.905,
      ReLU(Sobel x) alone 2.95); Sobel x and its negative give 0. Adam (0.05, 200 steps) from Sobel x + identity reaches
      1.5·10⁻³ and turns kernel 2 into the flipped edge; two identical starts stay twins (2.95 / 1.90), the
      symmetry-breaking lesson. Own component `TwoKernels.svelte`; the computation panel shows both sums, ReLUs and the
      output for a hovered cell. Python variant reproduces the path to 1e-15. Scoreboard no longer says "matched" in
      Algorithm mode
- [x] _Optimisers:_ third surface "Two valleys" (`twoValleys` in `surfaces.ts`: (x² − 1)² + 0.3x + y², shifted so
      the deep minimum at x ≈ −1.036 is 0; shallow valley 0.60 at x ≈ 0.960, ridge 1.32; start (1.8, 1.2) at 7.30).
      Defaults chosen so that only momentum (0.05 / 0.7) crosses the ridge (0.012 within 15 steps); gradient descent,
      Nesterov and Adam settle at 0.60; momentum at μ = 0.9 passes through the deep valley and rolls back. Which
      valley wins jumps with η and μ. Local minimum drawn as a ring, scenario line per surface, axis ticks show halves.
      Python variant matches the app for all four defaults
- [x] _Permutation importance:_ "Drop & refit": the chapter model is trained again without each column (new
      `dropColumnImportance`/`dropColumn` in `explain.ts`, which also return each refit's predictions; tested
      against sklearn with logistic refits, because boosting ties between equal splits once a column is gone on the
      small fixture set; on the loan data the boosted refits match sklearn exactly). Both charts scored by test log
      loss (accuracy jumps by whole decisions after a refit: dropping years in job "gains" 4.2 pp). Drop vs
      permutation: income 0.109 / 0.144, debt 0.071 / 0.094, years 0.006 / 0.060, age 0.002 / 0.027, district
      −0.002 / 0.002, application number −0.011 / 0.026; years and age dropped together −0.005. Seven fits take
      ~0.2 s, done the first time the example opens. Glossary term drop-column importance
- [x] _Partial dependence & ICE:_ "Centred lines" (c-ICE, new `centerIce` in `explain.ts`): every ICE line minus its
      value at the first grid point; default feature debt ratio, lines coloured by income (under 30 / 30–45 / 45 k€
      or more), y range from the centred lines. Debt ratio: lines start between P = 0.07 and 0.98; centred they end
      between −0.80 and −0.01 (middle half −0.49 to −0.20), the average at −0.35; under 30 k€ −0.44, from 45 k€ −0.22.
      The sketch starts at 0 with its first handle pinned there. Python variant (`centered=True`) matches. ICE glossary
      entry mentions c-ICE
- [x] _Baselines:_ "Delivery times" (`deliveries.ts`: 40 deliveries, time = 14 + 2.5 · distance + Exp(mean 12),
      rows 0–29 training, 30–39 test). A "Scored on" switch (training / test rows); the baseline and the linear model
      always learn from the training rows, the scoreboard compares yours with the fitted baseline, test rows are
      hollow. Training mean 36.8 min, median 31 (75 and 102 min pull the mean); on the test rows (mean 29.6, median 27)
      the mean scores MSE 155.3, R² −0.501, the median MSE 105.4, MAE 8.20, R² −0.019; linear model R² 0.333 train,
      0.208 test. Fixture case `dummy.split` (R² on a test split against the test mean). Python variant matches

### Phase 11 – Explainability & fairness ✅ (2026-12-25)

- [x] Eighth chapter `explainability` in `chapters.ts` with `ChapterArt` (a waterfall from base value to prediction);
      CLAUDE.md no longer counts chapters
- [x] Engine: `explain.ts` (permutation importance with sklearn's shuffle semantics, tree and ensemble impurity
      importance, `pdGrid` + ICE/partial dependence, coalition values, order contributions, exact Shapley values over
      the 2^p coalitions, per-group rates, `decide`, `equalizeThresholds`). Tested against scikit-learn
      (`permutation_importance` given the same shuffles, `feature_importances_` of a tree and of boosting,
      `partial_dependence` grid/ICE/average) and against Shapley values averaged over all orders in Python, so no
      `shap` dependency. A fully grown tree is not compared: its deep splits tie, and sklearn's own tree changes with
      `random_state`
- [x] Dataset `applications.ts`: 360 applications (240 train / 120 test): income and debt ratio drive repayment, years
      in job a little, age only through its 0.79 correlation with years in job, an application number as pure noise,
      group B with base rate 0.55 vs 0.75 and mostly in districts 3–4
- [x] Chapter model (`modules/explainability/model.ts`): gradient boosting, not the forest. Our forest uses its own
      RNG and was 20–30× slower for these computations; boosting (100 stages, depth 2, `min_samples_leaf=10`)
      matches `GradientBoostingClassifier` to 1e-16, because the minimum leaf size removes ties that made sklearn's own
      model depend on `random_state`. `fitBoosting` gained `minSamplesLeaf`. Its impurity importance still ranks the
      noise column 3rd (0.17)
- [x] Module _Permutation importance_
- [x] Module _Partial dependence & ICE_
- [x] Module _Shapley values by hand_
- [x] Module _Coefficients that mislead_
- [x] Module _Fairness metrics_
- [x] Glossary (15 new terms; partial dependence, coefficient and multicollinearity now point to the chapter), learning
      path "Look inside a model", `related` links from forest-boosting, threshold and multiple regression; a11y audit at
      zero in both themes, no overflow at 500 px
- `equalizeThresholds` keeps pairs with gap ≤ 5 pp (absolute): with 48 rows in group B, the smallest-gap rule picked
  degenerate pairs (precision parity at 0.93/0.94, 47 % accuracy). `minimaxThresholds` (smallest largest gap over the
  three criteria, accuracy ≥ 70 %) is the fairness scoreboard's target: one threshold of 0.43, 13.3 pp
- Coefficients: adding age does not flip years in job (0.066 → 0.079, age −0.0096); the lesson is the flat valley in the
  loss surface. The noise column's standardised coefficient (−0.45) is nearly as large as years in job's (0.49)
- Debt ratio's permutation importance on the 120 test rows (0.022) ranks below years in job; the module tells you to
  read test-set values with their spread

### Phase 12 – Deep learning ✅ (except the PyTorch/Keras snippet checker)

Replaces the separate DLLab101 idea from `../ProjectX/ideas.md` (§2.3).

- [x] Ninth chapter `deep-learning` in `chapters.ts` with `ChapterArt`; CLAUDE.md no longer counts chapters
- [x] `PythonPanel`: framework tabs NumPy / PyTorch / Keras. Only the NumPy tab has Run (Pyodide); the other two show a
      "run locally" note with the `pip install` line and a copy button. The module's `python.ts` returns one string
      per framework. Every other module keeps the single scikit-learn snippet
- [x] Engine: grow `nn.ts` by minibatch training curves with a validation split and early stopping, L2 weight decay,
      dropout (masks from `createRng`, injectable so tests can fix them), batch norm (train and inference mode), a conv
      layer with backprop (`conv.ts`), an embedding layer, and an autoencoder (MLP with a linear bottleneck).
      Source of truth: scikit-learn `MLPClassifier`/`MLPRegressor` where it covers the case (learning rate, batch
      size, `alpha`, `early_stopping`); PyTorch fixtures for dropout (fixed masks), batch norm, conv backprop and
      embeddings, generated offline by `scripts/gen_fixtures_torch.py` (PyTorch in `.venv` only, not in CI)
- [ ] `scripts/check_dl_snippets.py`: runs every module's PyTorch and Keras snippet in `.venv` and checks that it
      reproduces the app's numbers (exact where the weights are fixed, within tolerance after training). Run it by hand
      when a DL snippet changes; CI keeps running only the Pyodide-side checks
- [x] Module _Training curves_
- [x] Module _Weight decay & dropout_
- [x] Module _Batch normalisation_
- [x] Module _A deeper CNN on digits_
- [x] Module _Embeddings_
- [x] Module _Autoencoder_
- [x] Performance check: each live training stays interactive (target under ~20 ms per epoch on the digits subset);
      otherwise train in a Web Worker
- [x] Glossary terms, a learning path ("From perceptron to deep nets"), `related` links to chapter 7, a11y audit at zero
- Done so far in the engine: `training.ts` (train/validation curves, Keras `EarlyStopping`), `deep.ts` (layered nets:
  dense, activation, dropout, batch norm, embedding; weight decay as ½λΣW² on kernels; batch trainer), gradients and
  batch-norm statistics checked against PyTorch. The conv layer (in `deep.ts`, not a separate `conv.ts`) is checked
  against a scipy forward fixture plus finite differences, because torch was no longer installed; the autoencoder is a
  `denseNet` with a linear bottleneck
- Performance: dense nets on the tidal flat run on the main thread (~4 ms per epoch); the digits CNN needs ~55–90 ms
  per epoch (14×14) and the 20-run regularisation grid is heavy, so both train in Web Workers. The autoencoder's 150 epochs
  run on the main thread with a progress bar
- `check_dl_snippets.py` is still open: it needs torch and tensorflow back in `.venv` (with `--no-cache-dir`)
- Closing: learning path "From perceptron to deep nets" (8 steps), glossary terms early stopping, weight decay,
  dropout, batch normalisation, embedding, autoencoder, latent code; a11y audit of all pages at zero (light + dark)
- `deep.ts` runs about 0.3 GFLOP/s here (typed arrays are no faster): ~4 ms per epoch for 2-32-32-1 on 60 + 200 rows.
  Digits-sized training goes into a Web Worker
- torch and tensorflow were removed from `.venv` again (they and the pip cache filled the disk). Reinstall with
  `--no-cache-dir` only when `gen_fixtures_torch.py` or the snippet check has to run
- Training curves: default run (lr 0.001, batch 20) has its validation minimum at epoch 60 (0.445); patience 20 stops
  at 80. The NumPy snippet reproduces it; PyTorch and Keras matched to 4 decimals on the default case
- Weight decay & dropout (design): same tidal flat, 2-32-32-1, Adam 0.003, batch 20, 300 epochs, scored at the end.
  λ = 0.03 brings the final validation loss from 1.02 to 0.45, λ = 0.1 underfits; dropout alone only delays
  overfitting (best epoch 17 → 47, final loss still 0.87–1.3), together 0.439. Grid search (5 λ × 4 p) in a Worker
- Batch normalisation: 6 × 16 sigmoid net, SGD, batch 20. Without batch norm the spread of a unit's z over the batch
  shrinks 0.148 → 0.00001 by layer 6, the first layer's gradient is 3e-7 and the loss stays at 0.691; with it val
  0.450 after 100 epochs (lr 0.3). The default unit (layer 3) has σ²_B = 3.9e-5, so ε = 1e-5 matters: x̂ spreads 0.891

### Phase 13 – Clustering playground ✅ (2026-12-28)

- [x] Engine: `meanShift.ts` (flat-kernel climbs, sklearn's peak merging, `estimateBandwidth`), `spectral.ts`
      (k-NN affinity, normalised-Laplacian embedding with sklearn's sign flip, K-Means on it), `eigen.ts`
      (Householder + QL, for a few hundred points); `linkage` now uses Lance–Williams updates (same merges, O(n²) per
      merge). Tested against sklearn (`MeanShift`, `estimate_bandwidth`, `kneighbors_graph`, `spectral_embedding`,
      `SpectralClustering` labels via ARI) and against the textbook linkage
- [x] Dataset `shapes.ts`: blobs (1–6, five spreads), smiley, two moons, rings, packed circles, density bars, stretched,
      uniform, your drawing; noise 0–50 % on every shape, scored as one more part
- [x] Module _Clustering playground_: shape picker, compare grid (ARI or silhouette, click to open), one view per model
      with You/Algorithm modes, shared settings, URL hash state, Python snippet (all six scores match sklearn on the
      noisy smiley). K-Means steps from your centres or a random start, one assign/move at a time; centres stay
      draggable, and a drag mid-run restarts from there
- [x] Glossary (mean shift, bandwidth, spectral clustering), learning path "Find structure without labels", a11y audit at
      zero in both themes for all seven views (EN/DE), 2-column grid at narrow width
- K-Means module got the same Algorithm mode: start from your depots or a random start, step with "Next"
  (assign / move), drag a depot before or during the run to restart from there
- Dendrogram leaf dots shrink with the number of leaves (≥ 0.8 px), so 300 leaves no longer form a solid band

### Phase 14 – Judging clusters ✅ (2026-12-29)

- [x] Engine: `clusterScores.ts` (`silhouetteParts`/`silhouetteSamples` with a, b and the nearest other cluster,
      `calinskiHarabasz`, `daviesBouldin`, `withinSS`, `clusterMeans`, `matchLabels` for stable colours);
      `kmeans.silhouette` now uses it. Tested against sklearn on the K-Means labels and a hand-made grouping
      (non-contiguous ids, a singleton, a misplaced point)
- [x] Dataset `scoreLayouts` (`clusters.ts`): clear groups, close together, one far point, groups of groups, two moons
- [x] Module _Judging clusters_ (order 15, after K-Means): drag points or a group centre (moves the group rigidly),
      click a point for its a/b/s and its share of the inertia, move it to another group; silhouette diagram;
      score selector (all four or one): each score draws its own overlay (centre lines, a/b spokes, overall mean
      with between-lines, σ circles with worst-neighbour lines) and gets a breakdown panel; scoreboards your
      grouping vs K-Means for every shown score; km/m switch; Algorithm mode with the scores for k = 1…6
- [x] `DraggablePoints`: `onactivate` callback; its background rect only takes pointer events with `addOnClick`
      (layers below, e.g. the perceptron's hover targets, now get them)
- [x] Glossary (Calinski–Harabasz, Davies–Bouldin), learning path, link from K-Means
- [x] Rework of You mode (2026-12-30): one **Clusters** slider (1–10) for both modes; Paint groups / Move points
      tool (brush colours, click or drag across points, Enter on a focused point); K-Means compared at the same k;
      "you beat K-Means" note (silhouette, DB); k charts in both modes with your grouping as a green diamond; section
      "Can you beat K-Means?"; `--series-9/10` tokens; `matchLabels` pairs greedily above 7 clusters
- [x] Section _Scoring against known groups_ (added 2026-12-29): `ExternalScores.svelte` on `knownGroups` (36 points,
      three groups, A and B touching; shape = true group, colour = cluster). You: click points to cycle their cluster,
      presets true / merge A+B / split C / random; Algorithm: K-Means k = 2…5. Contingency table, Rand index, ARI, NMI,
      homogeneity, completeness; chance chart for random labels with k = 2…12 (Rand 0.50 → 0.65, NMI 0.04 → 0.21, ARI
      0). K-Means k = 3: ARI 0.77, NMI 0.82; merge: H 0.58, C 1; split: H 1, C 0.83. Engine `contingency`, `randIndex`,
      `normalizedMutualInfo`, `homogeneityCompleteness` (tested against sklearn); glossary term NMI
- [x] Section _How many clusters? The gap statistic_ (added 2026-12-29): `GapStatistic.svelte`, between "Where they
      agree" and "Scoring against known groups". Engine `gapStatistic`, `uniformReferences` (`clusterScores.ts`): 20
      reference sets uniform in the bounding box (mulberry32, reproduced in the snippet), K-Means with 50 restarts on
      the data and 10 on each reference set, s_k with √(1 + 1/B), Tibshirani's smallest-k rule. Tested against sklearn
      on the same reference sets (exact up to k = 3; above, local optima differ by ≤ 0.03 in log W). Six examples
      (new `oneCloud` + the five layouts). You: drag points, pick k, both maps (data, one reference set) at that k;
      Algorithm: the gap for k = 1…6 step by step, then the rule's tests. Results: one cloud k = 1 (silhouette still
      0.40 at k = 3); clear groups k = 1 although the gap is largest at 3 (k = 2 helps no more than on random data);
      groups of groups 2 (largest gap at 4); one far point 3; close 2; moons 1. Glossary term
- [x] Section _Other algorithms, same scores_ (added 2026-12-29): `ScoresAcross.svelte`, after "Scoring against known
      groups". Engine `withNoise` (`clusterScores.ts`: noise left out / −1 as one cluster / each alone, tested against
      sklearn). You: K-Means, Ward, single linkage (k) or DBSCAN (eps, min_samples, noise handling), noise as grey
      crosses, silhouette vs the true groups, CH, DB and ARI. Algorithm: each method tuned for the best silhouette (k =
      2…6; eps 0.3…1.5 step 0.05 × min_samples 3…8), DBSCAN three ways (noise left out, as a cluster, left out with ≤
      10 % noise); click a row to show it. Clear groups: DBSCAN 0.7/5 has 14 noise points, silhouette 0.85 left out vs
      0.25 as a cluster; tuned with noise left out, DBSCAN always picks eps 0.3 (> 80 % noise, silhouette > 0.9, ARI ≈
      0). Moons: single linkage and DBSCAN 0.9/3 find the moons (ARI 1, silhouette 0.29) vs K-Means 0.48 (ARI 0.26).
      The snippet (sklearn `DBSCAN`, `AgglomerativeClustering`) reproduces every row
- [x] AMI next to NMI (added 2026-12-29): engine `expectedMutualInfo`, `adjustedMutualInfo` (hypergeometric expected
      MI, arithmetic mean, sklearn's special cases; tested against `adjusted_mutual_info_score`). In "Scoring against
      known groups": AMI row, dashed AMI line in the chance chart (≈ 0 for k = 2…12 while NMI climbs 0.04 → 0.21),
      formula, snippet, glossary term. K-Means k = 3: AMI 0.81 (NMI 0.82)
- K-Means uses 50 restarts in the app and the snippet. Up to k = 4 every preset matches sklearn exactly; at k = 5 on
  "clear" and "close" the app finds a slightly lower inertia than `KMeans(n_init=50)` (19.13 vs 19.18, 8.42 vs 8.51).

### Phase 15 – t-SNE ✅ (2026-12-29)

- [x] Engine: `tsne.ts` (perplexity search on float32 distances, joint P, Student-t Q, KL and gradient, pull/push
      forces, sklearn's optimiser with gains, momentum and early exaggeration as a step-by-step `TsneRunner`, best map
      scale, nearest-neighbour agreement). Tested against sklearn `TSNE(method="exact")`: P, KL and gradient to 1e-9,
      the first 10 iterations to 1e-8, a full run with learning rate 2 to 1e-4. With the default learning rate even
      sklearn's own runs are chaotic (a 1e-10 nudge of the start moves the final map by tens of units), so there only
      the final KL is compared
- [x] Module _t-SNE_ (order 55, after PCA): 24 hand-picked digits (8 typical zeros, ones and sevens, plus seven #309
      whose pixel neighbours are all ones), drag them, click one for its 5 closest digits in pixels vs on the map, force
      arrows, map-size slider with "best size"; Algorithm mode from your map or a random start (path every 5
      iterations), KL curve with the end of exaggeration; scoreboard against the best of 5 runs. Section "All 600
      digits": PCA vs t-SNE (exact, ~1 s per 1000 iterations, animated; `max_iter` 100 000 since 2026-12-30, with
      Pause/Continue: at 5 and 30 runs never converge and hit the limit after about 4 min; KL 0.84 / 0.81 / 0.79 at
      1000 / 5000 / 100 000 for perplexity 5, 0.84 / 0.81 / 0.81 for 30; agreement ≈ 85 % throughout; perplexity 100
      stops at 900), perplexity 5/30/100, random restarts,
      nearest-neighbour agreement (pixels 85.8 %, PCA 32.8 %, t-SNE ≈ 85 %)
- [x] First example _Colours_ (added 2026-12-30), now the default; the digits are the second option of the example
      switch. 24 swatches in `setup.ts` (`SWATCHES`): red, yellow, green and blue families of one hue each, HSL lightness
      0.38–0.66, plus one purple (#24) whose nearest colours in RGB are the reds, all far away. Every family colour's
      two nearest are in its own family (the lightest red's third is a yellow). Perplexity 5: best of 5 runs KL 0.061
      (sklearn 0.062–0.07), the start layout 2.07 (same in sklearn); t-SNE separates the families and attaches the purple
      to the reds. Python variant with the RGB rows; tests in `setup.test.ts`
- [x] Colours: slider _Grouping_ 0–1 (added 2026-12-30), `swatchColours` in `setup.ts`. At 1 the four groups, at 0 the 24
      colours evenly around the colour circle (hue (i − 2)·15°, S 0.8, L 0.5; every 60° on a swatch, so all RGB steps
      are equal, 51); in between hue, S and L move linearly. Names from the hue (`hueName`). At 0 t-SNE draws a closed
      ring at every perplexity (KL 0.483 at 2, all 5 runs; sklearn the same). Ring tears into arcs at 0.1 (perplexity
      2), holds to about 0.2 at 5; at 15 the groups still sit on a circle up to 0.6
- [x] Colours: `ColourWheel.svelte` above the map (added 2026-12-30): every swatch at its hue angle (red at the top),
      distance from the centre = lightness, a hue rim, the selected swatch outlined; swatches glide when the grouping
      changes (not with reduced motion)
- [x] Colours: drag swatches on the colour wheel (added 2026-12-30): angle → hue, distance → lightness (0.2–0.75),
      saturation kept. The first drag makes the set your own (caption says so; the Grouping slider or Reset brings back
      the generated colours; the snippet lists your colours). Your own colours are not cached; the best of 5 runs is
      recomputed on every move (a few ms for 24 points). A gap in the ring at grouping 0 gives an open chain
- [x] Early stops explained (2026-12-30): `TsneRunner.stopReason` / `TsneState.stopped` ('max-iter', 'no-progress',
      'small-gradient'). At perplexity 2 on the colours, sklearn's own optimiser comes apart after the exaggeration in
      about 8 of 20 runs (KL jumps by ~3, stops after 700–950 iterations at KL 0.36–2.2); the app does the same. The
      phase text now says "stopped without converging, best at iteration b (KL k)" when the final KL is above
      best / 0.85, otherwise "no progress for 300 iterations", instead of "Done"
- [x] Iteration limit 1000 / 2000 / 5000 (`max_iter`, also in the snippet and the five reference runs; ~200 frames per
      run). At the limit the phase text says the run did not converge (KL still falling over the last 100 iterations,
      or flat but the stopping rule never met: at perplexity 15 many runs sit at KL ≈ 0.15 at 1000 and drop to 0.03
      later). A tiny gradient now reads "Converged". The t-SNE bar takes the lowest final KL of the five reference runs
      and your finished runs with the same data, perplexity and limit; label "best run so far" once yours is lower at
      three decimals
- [x] `LatentMap` moved from the autoencoder to `lib/viz/LabelMap.svelte` (shared, in the gallery)
- [x] Section _What the map hides_ (added 2026-12-29): `MapHides.svelte` with three 2-D inputs (`tsneShapes`, 120
      points each) next to their exact t-SNE maps, perplexity 5/30/100, animated. Group sizes (spread ratio 8.0 in the
      input, ≈ 1.0 on the map at 30, 1.6 at 100), distances (gap ratio 4.0, ≈ 1.0 / 1.3 / 3.5), pure noise (best K-Means
      silhouette 0.35, ≈ 0.6 on the map at 5). sklearn lands close but not identical (chaotic runs); test checks the
      effects with margins. The "groups that appear are real" bullet now warns about islands at low perplexity
  - [x] Fourth example _Swiss roll_ (2026-12-29): `swissRoll` (300 points, sheet coordinates = arc length × height);
        the left plot shows its PCA (looks along the axis, height lost). Score `neighboursKept` (`tsne.ts`): share of
        the 10 nearest sheet neighbours kept, PCA 49 %, t-SNE ≈ 85 % at 30 (76 % at 5, 72 % at 100); sklearn gives the
        same 49 % / 85 %. Colours fade series-1 → series-2 along the roll
  - [x] Examples after Wattenberg et al., "How to Use t-SNE Effectively" (Distill 2016), added 2026-12-30, own data
        and text. Perplexity 2/5/30/50/100, `max_iter` 100 000 as a safety net (snippets: 5000); runs end by
        sklearn's rules, at the limit or on Pause (which also scores the map). At 2 and 5 sklearn's rules never fire
        (the map keeps growing, the KL creeps down), so those runs go to the limit (120 points ≈ 13 s in Chrome).
        Animation (`pace.ts`): 3 iterations per frame up to 300, then as many as fit in 12 ms. Pause/Continue and **Random start**. _Distances_: switch 40/200 points per group (`distances200`):
        at 200 the gap ratio is ≈ 1.0 at every perplexity (sklearn 1.0–1.02; also after 100 000 iterations). _Pure noise_: switch 2/100 dimensions
        (`noise100`, left plot = first two coordinates): at 5 the 2-D cloud clumps (silhouette 0.57), the 100-D one
        not (0.36; sklearn 0.55 / 0.37). New _Group in a group_ (`nested`, 2 × 75 in 50-D, sd 10 and 0.2): spread
        ratio 49.6 in the input, 2.4 at 30, 3.4 at 50 with a ring around the inner group, ~260 at 100 (inner group a
        dot); sklearn the same. New _Knot_ (`trefoil`, 200 points; colour blue → orange → blue along the loop),
        score `loopBreaks` (`tsne.ts`, steps stretched > 6× the median): at 2 runs tear differently (at 5000 iterations app
        1–6, sklearn 0–1; at 100 000 most close the loop again: 0, 1, 6, 0, 0, 0), at 30 and 100 every run 0.
        Distances at 30 never converges and the far group keeps drifting: gap ratio 1.3 / 2.1 / 4.6 at 1000 / 5000 /
        100 000 (sklearn 2.11 at 5000); at 50 it converges at 2.1, at 100 at 3.5. The other numbers hardly move.
        The 100-D and 50-D inputs are served as `static/data/tsne-*.csv` for the snippets, written by
        `scripts/gen_tsne_shapes.ts` (run with node; a test checks they match). Skipped from the article: the elongated 50-D
        Gaussian and the two parallel lines (subtle effect)
  - [x] 3-D view (2026-12-30): `lib/viz/Scatter3D.svelte` + `project3d.ts` (orthographic, yaw around the `up`
        axis, pitch; drag or arrow keys, `role="slider"`; box wire frame, depth-sorted points, farther = smaller and
        paler; optional closed path; in the gallery). Swiss roll and Knot show their input in 3-D by default, with a
        _Left plot_ switch to the flat view (PCA / from above)
- [x] Glossary (t-SNE, perplexity, KL divergence), learning path "Find structure without labels"
- [x] Section _UMAP for comparison_ (added 2026-12-29): engine `umap.ts`, the classic algorithm of umap-learn
      (`compatibility_layout=True`) with exact neighbours: `nearestNeighbours`, `smoothKnnDist` (ρ, σ by bisection),
      `fuzzyGraph` (fuzzy union), `findAB` (Levenberg–Marquardt like `curve_fit`), `pcaStart`, `UmapRunner` (SGD with
      negative sampling, one epoch per step). Tested against umap-learn 0.6.1: kNN, ρ/σ, every graph edge and a/b
      exactly (float32 tolerance); full runs on the 600 digits by nearest-neighbour agreement (within 0.04 of three
      umap-learn seeds; its SGD uses numba's own random numbers). `UmapCompare.svelte`: t-SNE (perplexity 30) and UMAP
      side by side from the PCA map, n_neighbors 5/15/50, min_dist 0/0.1/0.5, agreement and measured times. Results:
      UMAP ≈ 78 % (5: 82 %, 50: 73 %, min_dist 0.5: 70 %) vs t-SNE 85 %; optimisation ≈ 0.45 s vs 1.6 s. The snippet
      uses umap-learn if installed, otherwise a NumPy version of the same algorithm (runs in Pyodide, 78 %). Glossary
      term UMAP; umap-learn added to the fixture setup in CLAUDE.md

### Phase 16 – UMAP ✅ (2026-12-29)

- [x] Engine (`umap.ts`): `directedWeights`, `weightMatrix`, `crossEntropy` (fuzzy-set cross-entropy over all pairs,
      q clipped to [1e-4, 1 − 1e-4]), `bestScale` (golden section on log c), `mapStart` (umap-learn's per-axis stretch
      to [0, 10] for any start; a flat axis keeps span 1), `umapPath`. Fixture `umapHand`: umap-learn's graph of the 24
      digits, cross-entropy and best size of a fixed map for n_neighbors 4/5/8 × min_dist 0/0.1/0.5 (NumPy), and the
      cross-entropy of five umap-learn runs from random starts; our runs land within 4 of their mean
- [x] Module _UMAP_ (order 60): numbers for n_neighbors 5, min_dist 0.1: grid start 102.4, grouped by label ≈ 87 (17 of
      63 edges join different digits), UMAP best of 5 ≈ 28, a map tuned directly on the cross-entropy ≈ 21 (looks the
      same: same group spread and edge lengths), UMAP's map with every group spread ×3 ≈ 39. Runs are chaotic: Node
      gives 27.8 for the best of 5, Chrome 28.5. The algorithm view follows the current step with 18 px thumbnails
- [x] `UmapCompare` and its snippet moved from t-SNE; the t-SNE section "UMAP for comparison" is now a short pointer.
      Both snippets share a NumPy UMAP (`fuzzy_graph`, `find_ab`, `stretch`, `umap_layout`) and use umap-learn with
      `compatibility_layout=True` when installed
- [x] Glossary: neighbour graph, negative sampling, min_dist; UMAP term points to the module; learning path
      "Find structure without labels" ends with UMAP

### Phase 17 – PCA in 3-D ✅ (2026-12-30)

Asked for on 2026-12-30: a 3-D PCA example with an ellipsoid instead of an ellipse. Builds on `Scatter3D` (see
Phase 15). **Decided (2026-12-30): its own section** _PCA in 3-D_ in the PCA module, between "Your own cloud" and
"Compressing digits", like t-SNE's _What the map hides_ (the 2-D simulation's angle sweep and drag handle don't carry
over to 3-D), not a third option of the existing example switch.

- [x] Data (`lib/data/clusters.ts`): `ellipsoid3d(sds)` from 60 whitened standard-normal triples (seed 63; sample
      covariance exactly the identity, like `correlatedCloud`), stretched by `sds`, turned by `ELLIPSOID_AXES`
      (40° about x₃, 35° about x₂, 25° about x₁), rounded to 2 decimals. `ELLIPSOID_SDS` = (3, 1.5, 0.5): 78.3 / 19.6 /
      2.2 %, plane 97.8 %; `FLAT_SDS` = (3, 1.5, 0.1): 79.9 / 20.0 / 0.09 %, plane 99.9 %. PC1 sits at turn 40°,
      tilt 35°, so the integer sliders can hit it exactly. Switched by a `SegmentedControl` (Ellipsoid / Almost flat)
- [x] Engine (`lib/ml/pca.ts`): `varianceAlong(X, w)` (any dimension), `direction(azimuth, elevation)`, `anglesOf`,
      `cross`, `planeVariance`, and `perpendicular(azimuth, elevation, angle)`. Deviation from the plan: the plane at
      right angles uses the spherical tangent basis (level / uphill) instead of a cross product with the least aligned
      axis, so the second axis never jumps while you aim the first and stays defined straight up. `viewAlong(d)` in
      `project3d.ts` (face-on / edge-on buttons). Tests against sklearn values for both clouds (hard-coded in
      `unsupervised.test.ts`, like the units case, since the data come from TS) plus orthonormality, the
      three-variances-add-up identity, and `viewAlong`
- [x] Component `pca/Pca3D.svelte`: fixed frame for both clouds; your axes (series-3, axis 2 dashed) as double-ended
      arrows ±2 sd, the plane as a patch ±2 sd, dotted drops to the plane; Algorithm mode steps PC1 → PC2 + plane →
      PC3 (Stepper, 900 ms), then the 3-D and flattened views show PCA's plane; Scoreboard of the plane's share;
      three Spread strips (your axis 1, axis 2, the normal = lost; PC1–PC3 once PCA's plane shows; hover draws the
      strip's axis in 3-D), as in the 2-D sections; bars of the explained variance ratios; buttons "Look at the plane
      face-on", "Look along the plane", "Reset view". Arrow labels hide when the arrow points at the viewer
- [x] Python (`python3d`): 60 rows, your axes from turn/tilt/angle, `PCA(n_components=3)`, a 3-D matplotlib scatter
      with PC and your arrows, and your plane next to PCA's plane; checked in `.venv`
- [x] Content EN/DE: section with intuition, the two steps, the numbers above, the almost flat cloud, five TryThis
      tasks; formula `Σ w = λ w` and "p × p" sentence in the key formulas
- [x] Verify: check, lint, test; screenshots EN dark, DE light at `W=500`, Algorithm mode with the edge-on view; drag
      test on `rect.handle` (aria-valuetext 29°/20° → 63°/32°); a11y audit 0 in both themes
- [x] Glossary: _principal component_ gets "p features → p components, eigenvectors of the p × p covariance matrix"

### Phase 18 – Top-down (divisive) clustering ✅ (2026-12-30)

Asked for on 2026-12-30. **Decided: a short section** _Top down: splitting instead of merging_ in the hierarchical
module (after the TryThis of "Forty houses, four linkages"), with **bisecting K-Means** (sklearn `BisectingKMeans`)
instead of DIANA (no sklearn/scipy reference, exact split exponential). BIRCH went to the chapter backlog as its own
module.

- [x] Engine (`lib/ml/bisecting.ts`): `spread`, `centre`, `splitByLine`, `bisect` (exact best 2-means split in 2-D: every
      line through two points, turned or shifted a little either way), `DivisiveTree` (node 0 = all; split s adds nodes
      2s + 1, 2s + 2), `withSplit`/`withoutLastSplit`, `leafGroups`, `totalSpread`, `treeLabels`, `bisectingKMeans`
      (biggest_inertia), `firstSplits`. Fixtures: `bisecting` (three data sets, k = 2…6, `n_init=50`, five seeds must
      agree; `n_init=10` finds a worse first split on the settlements in about 1 of 6 runs). Settlement inertias for
      2–8 clusters hard-coded in the test
- [x] Data story (settlements): first split west | east (462.18 → 250.00 km²) beats river | south (268.95), so the
      river is cut in two for good; 3 groups 151.45 (ARI 0.66), 4 groups 65.40 (0.86). By hand river, then town |
      hamlet = the settlements with 138.83 < 151.45 (K-Means finds 138.83)
- [x] Component `hierarchical/TopDown.svelte`: map with a finite cutting line (two handles): it splits the one group whose
      convex hull it reaches into (`segmentReaches`; hulls of line-split groups never overlap), along its extension
      (drawn faintly inside the group); two groups reached → "shorten it"; preview colours, Split / Undo (up to 8 groups); tree of blocks (height = spread, width =
      houses); Scoreboard of the spread left vs bisecting K-Means at the same number of groups; Algorithm mode steps the
      7 splits (line = perpendicular bisector of the two centres); own PythonPanel (`pythonTopDown`)
- [x] Content EN/DE, formula (split drop = Ward's merge cost), takeaway sentence, glossary _divisive clustering_
- [x] Algorithm mode: _Groups_ control (1–8, seeks the playback) and Ward linkage cut into as many groups next to it
      (Scoreboard: Ward grey, bisecting orange); snippet adds Ward. Text: top-down fails at three groups, the number
      that matters here, but beats Ward at two (250.00 vs 268.95) and four (65.40 vs 69.40); the spread does not single
      out three (best 1–4 groups: 462.18 → 250.00 → 138.83 → 63.62)
- [x] Second example _Two towns and a road_ (`roadHouses`, seed 5: two towns of 16, sd 0.6, 5.6 km apart, a road of
      8 houses 0.4 km apart; road houses belong to the nearer town). Finding first: on clean two-group data Ward and
      bisecting K-Means agree (same objective); a bridge fools single linkage. Here every linkage first makes the road one
      group, then gives it whole to the east town: complete/Ward 63.58, average 70.24 (ARI 0.63), single chains (0.00);
      bisecting cuts the road in the middle (46.41, ARI 1). At 3 groups Ward wins (towns + road, 27.04 vs 32.21). Up to
      4 groups (sklearn's seeds disagree from 5). The comparison linkage is selectable (Ward for the settlements,
      single for the road); engine ties now in tree order as sklearn

### Phase 19 – BIRCH ✅ (2026-12-30)

Asked for on 2026-12-30 (noted in the chapter backlog after Phase 18). Its own module `clustering/birch` (order 35,
between hierarchical clustering and Gaussian mixtures).

- [x] Engine (`lib/ml/birch.ts`): `CFTree` (insert one point, sklearn's `_CFNode.insert_cf_subcluster` and
      `_split_node` with the same products in the same order: distances as (−2·c·x) + ‖c‖², merge radius with
      (1/N)·LS, split seeds = argmax of (−2·cᵢ·cⱼ + ‖cᵢ‖²) + ‖cⱼ‖², linked leaves), `InsertEvent` (absorb/new, the
      entry compared, merged radius, path, splits, root growth), `snapshot`, `birchPath`, `globalStep` (Ward on the
      centres via `linkage`/`cutTree`, then `pairwise_distances_argmin`'s formula), CF helpers (`pointCF`, `addCF`,
      `radiusOf`, `mergedRadius`, `fitsWithin`, `summarySpread`). Fixtures `birch`: three sets (blobs, uniform, the app's
      2,000 strikes read from `static/data/birch-strikes.csv`) × seven (T, B) pairs; tree shape, leaf counts and centres
      match sklearn bit for bit, labels up to numbering (group sizes for the strikes)
- [x] Data (`lightningStrikes`, seed 23): 2,000 strikes from three storm cells (45 / 25 / 30 %, sd 0.9 / 0.6 / 1.0)
      in random turns; the first 40 are the hand stream. CSV via `scripts/gen_tsne_shapes.ts`, a test checks it
- [x] Story numbers (T = 0.8 km): 40 strikes → 9 summaries (B = 50); by hand 8 (strike 30: closest summary 0.83 km,
      another one 0.71 km); B = 3 → 10 (strike 11 goes down the wrong branch: 1.82 km instead of 0.40 km), height 3,
      splits at 4, 18, 30; Ward k = 3 on the centres: ARI 1. 2,000 strikes → 22 summaries (the last at strike 663),
      hidden spread 4.0 %, ARI 0.98; T = 0.5 → 61 (1.8 %), T = 1.6 → 3 (16 %), T = 1.0 → ARI 0.86, T = 2 → 4 > 3;
      reversed 21, west to east 15 (1,114 instead of 763 km²)
- [x] `Simulation.svelte` (You: click a summary or New summary, refusal message, hover preview of the merged radius,
      BIRCH's choice / rule for the rest, Undo; Algorithm: Stepper over the 40 strikes + the global step, step texts
      incl. "the walk down the tree never sees it", B = 2/3/4/50, leaf colours, `CFTreeView.svelte`), `Stream.svelte`
      (T, order, k; Stepper in chunks of 50; growth curve), two PythonPanels (`python`, `pythonStream` with
      `partial_fit` in chunks; checked in `.venv`)
- [x] Content EN/DE, key formulas (CF, additivity, centre and radius), glossary _BIRCH_, _clustering feature_
- [x] BIRCH in the clustering playground (2026-12-30): seventh model (setting T, B = 50 fixed, shared k), compare grid
      now 4 columns. You: BIRCH's summaries are given, you do the global step by painting them into groups (click or
      drag, brush per group, start from BIRCH's groups); Algorithm: the points stream into the tree (Stepper,
      ~6 s), then Ward on the centres. Same partitions and subcluster counts as sklearn on five shapes; two moons at
      T = 0.5: Ward 0.18, best painting 1.00 (T = 2: 0.20)

### Phase 20 – Baselines ✅ (2026-12-30)

Asked for on 2026-12-30. Its own module `evaluation/baselines` (order 5, first in the chapter), two sections
shipped together.

- [x] Engine (`lib/ml/baseline.ts`): constant losses (`constantMse`, `constantMae`, `medianOf` as numpy), `r2Of`,
      `bestConstant`, `runningConstant`, `meanBaseline` (ModelSpec), the four `DummyClassifier` strategies
      (`flagProbability`, `drawPredictions`), `balancedAccuracy`, `countsOf`, `expectedScores` (exact expected F1 over
      Bin(nPos, p) × Bin(nNeg, p)), `bestStrategy`. Fixtures `dummy` (DummyRegressor/DummyClassifier, scipy binomial
      expectations, balanced accuracy of a random draw)
- [x] Story numbers: mean 1,160.8 € (MSE 122,151, √MSE ≈ 350 €), median 1,150.5 € (MAE 294.0, flat between 1,147
      and 1,154), start 900 € (R² −0.557), linear model 1 − 22,418 / 122,151 = 0.816. Parts: always good 0.800 / 0.5 /
      0, always defective 0.200 / 0.5 / 0.333, coin 0.500 / 0.5 / 0.285, by share 0.680 / 0.5 / 0.198; quality model
      (score ≥ 0.50) 0.940 / 0.944 / 0.864
- [x] `Simulation.svelte` (flat line with one handle, squares or sticks, score-per-constant curve, running mean/median
      Stepper, linear model on/off with R²), `Classification.svelte` (10×10 grid of parts, rule and score, Draw again,
      confusion matrix, expected scores; Algorithm counts the classes 5 per step, then best rule vs. quality model and
      the full table); two PythonPanels (checked in `.venv`)
- [x] Content EN/DE, key formulas (best constant, R², expected accuracy, balanced accuracy = ½), glossary _Baseline_,
      _Balanced accuracy_; learning path "Your first model" (before the threshold module)

### Phase 21 – Building new features ✅ (2026-12-30)

Asked for on 2026-12-30: features made from domain knowledge (A + B, A − B, A · B, A / B) instead of the raw inputs.
Its own module `features/feature-construction` (order 35, between polynomial features and feature selection). Ships
with all four examples at once (the one-example-first rule was dropped on 2026-12-30).

- [x] Engine (`lib/ml/features.ts`): constructed columns (`Construct`, `constructColumn`, `withConstructs`,
      `constructCandidates`: per pair +, −, ·, a/b, b/a), `fitBuildModel` (tree, or `LinearRegression` /
      `make_pipeline(StandardScaler(), LogisticRegression(C=1e4))` by damped Newton, `fitLogisticDamped`),
      `buildScore`, `buildCv` (`KFold(5)`), `searchConstructs` (first best on exact ties, `beats` with a relative
      1e-9 tolerance for "better than the raw columns"). Fixtures `construct` (CV of every candidate for trees of depth
      1/2/3/5 and the linear models, trees on duplicated columns node by node)
- [x] `growTreeSklearn` (`lib/ml/tree.ts`): sklearn's best splitter including its tie order: `our_rand_r` seeded with
      `RandomState(0).randint(0, 2³¹−1)` = 209652396, Fisher–Yates feature draws with the constant-feature
      bookkeeping, proxy scores (Gini −n·G, squared error s²/n) compared strictly, X in float32. Columns built from
      each other tie often (check-in vs. check-out, a/b vs. b/a); with whole-number targets the sums are exact and the
      ties reproduce. All 868 app configurations (4 examples × depth 1–6 + linear × raw / 15 candidates with and
      without raw) match sklearn 1.10, CV and test; Pyodide's sklearn 1.8 agrees
- [x] Data (`data/features.ts`): `loanApplicants` (income, costs in €, age; repaid if income − costs + noise > 400 €;
      65 of 120 repaid), `courierTrips` (minutes = 60·d/v + 4·stops + 3, whole minutes; stops 1–7 so ratios stay
      finite), `carpets` (price = 20 + 40·l·w), `hotelStays` (January/February, bill = 89·nights + 25·guests)
- [x] Story numbers (80 train / 40 test): loans, tree depth 2: test 0.800 → 0.950 with income − costs (CV 0.650 →
      0.925, 4 leaves); logistic 0.925 with or without it, nothing beats the raw CV 0.950. Courier, linear: RMSE 6.6 →
      1.26 with distance / speed. Carpets, linear: 70.3 → 12.8 with length · width (12.7 without the raw columns).
      Hotel, tree depth 2: 412 → 100 with check-out − check-in (depth 4: 36); linear 16.7 either way, weights ±89
- [x] `Simulation.svelte` (example switch, column builder with up to two columns and keep/drop raw, tree with depth
      1–4 or the linear model, raw-plane chart with `DecisionRegion` or `PredictionMap` bands and iso-lines, true rule,
      new-column chart with the tree's splits, Algorithm: stepper over the 15 candidates with CV bars and test rings)
- [x] Content EN/DE, formulas, glossary _feature construction_, learning path (after polynomial features), `related`

## Additional examples (backlog)

- _Polynomial & interaction features:_ two continuous inputs with an interaction shown as a tilted, twisted surface (contour lines); fewer training rows, where high degrees overfit clearly.
- _Distance measures:_ word counts of short texts (cosine finds the same topic regardless of length, Euclidean groups by length); distance-weighted votes; Mahalanobis distance for correlated features.
- _Feature selection:_ backward elimination and the lasso path as alternatives; selecting on all rows before CV (with 200 noise columns) as a leakage trap.
- _Data leakage:_ preprocessing leakage (scaler or feature selection fitted on all rows before the split), and duplicated rows that end up in both train and test folds.

- _Linear regression:_ a log-target example (prices).
- _Ridge & Lasso:_ Elastic Net (a third penalty in the five-feature example).

- _Logistic regression:_ a 1-D view of the sigmoid against the signed distance.
- _K-nearest neighbours:_ distance-weighted votes.
- _Decision tree:_ a regression tree on 1-D data.

- _Cross-validation:_ grouped or time-ordered data where random folds leak.
- _Hyperparameter search:_ nested CV for an honest score of the search itself.

- _UMAP:_ the "What the map hides" shapes and the Swiss roll (group sizes, distances, noise; min_dist); `transform`:
  place new digits on an existing map (start at the weighted mean of their neighbours, then optimise with the map
  fixed), something t-SNE cannot do.

- _Exponential smoothing:_ damped trend.
- _ARIMA:_ a seasonal series (SARIMA, seasonal differencing at lag 12).
- _Prophet by hand:_ prediction intervals from trend uncertainty.
- _Lag features & ML:_ gradient boosting instead of a single tree.

- _The perceptron:_ the averaged perceptron.
- _Backpropagation:_ a 2-2-2 softmax output.
- _MLP on digits:_ a confusion matrix next to the strip; two hidden layers; noisy test digits.
- _Convolution:_ a second layer on the pooled maps; stride 2 instead of pooling.
- _Optimisers:_ a surface with a saddle point; RMSprop; noisy (stochastic) gradients.

- _Permutation importance:_ scored by AUC instead of accuracy.
- _Partial dependence & ICE:_ a 2-D partial dependence of income × debt ratio (contours).
- _Shapley values by hand:_ the same applicant on the log-odds scale (additive over the trees); sampling a few hundred orders (permutation SHAP) vs. the exact values.
- _Coefficients that mislead:_ bootstrap refits that show how far the years-in-job / age pair wanders along the valley.
- _Fairness metrics:_ calibration within groups; equalised odds (TPR and FPR together).

## Later ideas (from the playground's wishlist)

Anomaly detection, prediction intervals, VAE. Autoencoder and embeddings moved to chapter 9;
transfer learning and LSTM go to LLM_Explorer (pretrained weights, too heavy in pure TS).

## Porting notes (playground → TS)

- K-Means step loop: `pages/uml-kmeans.py:41-100` (`assign_clusters`, `compute_new_centroids`, `step`).
- Perceptron/gradient descent with a stable sigmoid and BCE: `pages/dl-perceptron.py:36-120`.
- Forecast baselines: `pages/utils/ts_models.py:32-76` (`baseline_forecast`).
- CNN kernels and max pooling: `pages/dl-cnn.py` (`KERNELS`, `max_pool`).
- Lag/rolling/calendar features and recursive forecast: `build_features`, `ml_recursive_forecast`.
- Tree split geometry: `get_split_lines` (rebuild it from our own CART instead of sklearn's fitted tree).
