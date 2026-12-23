# MLLab101

An interactive overview of machine learning, in English and German: features, regression, classification,
evaluation, clustering, time series and neural networks. In every module you fit the model by hand first: drag the
line, ask the tree's questions, place the centroids, tune the weights. Then the algorithm fits it, and you compare
scores. Each module also shows scikit-learn code that reflects the current settings and runs in the browser.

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
python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn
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
