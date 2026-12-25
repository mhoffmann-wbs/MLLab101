# MLLab101

An interactive overview of machine learning, in English and German: features, regression, classification,
evaluation, clustering, time series and neural networks. In every module you fit the model by hand first: drag the
line, ask the tree's questions, place the centroids, tune the weights. Then the algorithm fits it, and you compare
scores. Each module also shows scikit-learn code that reflects the current settings and runs in the browser.

Live: https://mhoffmann-wbs.github.io/MLLab101/

![Start page with the chapters](docs/screenshots/home.png)

| You fit the line, the scoreboard compares                            | A leaky column: 98 % in cross-validation, 47 % live       |
| -------------------------------------------------------------------- | --------------------------------------------------------- |
| ![Linear regression by hand](docs/screenshots/linear-regression.png) | ![Data leakage module](docs/screenshots/data-leakage.png) |

## What's inside

49 modules in nine chapters, each in English and German:

1. **Data & features**: scaling, encoding, polynomial and interaction features, feature selection, data leakage
2. **Regression**: linear regression by hand, the loss surface, multiple and polynomial regression, ridge & lasso
3. **Classification**: logistic regression, k-nearest neighbours, decision trees, random forest & boosting, SVM, naive Bayes
4. **Model evaluation**: confusion matrix & threshold, cross-validation, bias–variance, hyperparameter search
5. **Unsupervised learning**: k-means, DBSCAN, hierarchical clustering, Gaussian mixtures, PCA
6. **Time series**: decomposition, baselines, exponential smoothing, ARIMA, Prophet by hand, lag features, time series CV
7. **Neural networks**: perceptron, activations & XOR, backpropagation, an MLP on digits, convolution, optimisers
8. **Explainability & fairness**: permutation importance, partial dependence & ICE, Shapley values by hand, misleading
   coefficients, fairness metrics
9. **Deep learning**: training curves & early stopping, weight decay & dropout, batch normalisation, a deeper CNN on
   digits, embeddings, autoencoder

The start page suggests nine learning paths, and a glossary of about 160 terms links each term to the
modules that explain it. All models are written in TypeScript and tested against scikit-learn, statsmodels and scipy.

![Glossary in German, dark theme](docs/screenshots/glossary-de.png)

## Development

Requires Node ≥ 22.17.

```sh
npm install
npm run dev        # http://localhost:5173
npm run check      # type check
npm run lint       # prettier + eslint (npm run format to fix formatting)
npm test           # unit tests (vitest), checked against scikit-learn fixtures
npm run build      # static site in build/
```

To regenerate the scikit-learn reference values:

```sh
python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn statsmodels pandas
.venv/bin/python scripts/gen_fixtures.py
```

To preview the build exactly as GitHub Pages serves it:

```sh
BASE_PATH=/MLLab101 npm run build && BASE_PATH=/MLLab101 npx vite preview
```

## Deployment

Every push to `main` runs checks, lint and tests, then builds and deploys to GitHub Pages
(`.github/workflows/deploy.yml`). In the repository settings, set **Pages → Source** to **GitHub Actions**.

See [PLAN.md](PLAN.md) for the roadmap.
