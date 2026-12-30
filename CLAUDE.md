# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MLLab101 is an interactive, bilingual (EN/DE) web app that gives an overview of machine learning: feature
engineering, regression, classification, evaluation, unsupervised learning, time series and neural networks. It is a
sibling of StatLab101, SQLLab101, PandasLab101 and ETLLab101 (in `../`) and shares their stack and conventions. It is
deployed as a static site to GitHub Pages.

The guiding idea is **"be the model"**. In every module you first reproduce the model by hand: drag the line, choose
the tree's questions, place the centroids, set the Fourier terms, tune the weights. Then the algorithm fits the same
model, step by step where that makes sense, and a scoreboard compares your score with its score.

- `PLAN.md` holds the agreed decisions, the module list and the phased roadmap. **Check it for the current phase
  before starting work, and tick off modules and phases when they are done.**
- `../StatLab101` is the reference for anything shared (shell, viz primitives, Python panel, scripts). If something
  exists there, copy and adapt it; don't reinvent it.

Content rules:

- The text addresses the reader as "you"/"du" and never names a target audience (no "students", "bootcamp" etc.).
- Every module ships with both `en` and `de` content.
- Module text structure: short intuition → simulation in **You** mode (manual fit) → **Algorithm** mode (the algorithm
  fits, animated where possible) → `<TryThis>` tasks → key formula(s) → short takeaway.
- Every `## ` section starts with a divider: a `---` line, with a blank line before and after it (without the blank line
  before, markdown reads the text above as a heading).
- Put a `---` line (with a blank line before it) above every `##` heading: it renders as the divider between sections.

Always ship a module with **one** example first. Note further example ideas in the "Additional examples" backlog in
PLAN.md, and add them later as a switch inside the same module:

- The switch is a `SegmentedControl` labelled `t(lang, 'fit.example')` at the top of the simulation panel, with the
  scenario text beside it; switching clears any fit path. `regression/linear-regression` shows the pattern.
- The original example stays the default (first option).
- Each example has its own scenario text, defaults and Python snippet variant.

## Commands

```bash
npm run dev                     # dev server
npm run check                   # svelte-check (types)
npm run lint                    # prettier --check + eslint; `npm run format` fixes formatting
npm test                        # vitest, all tests once
npx vitest run src/lib/ml/linreg.test.ts -t "gradient descent"   # single file / single test
BASE_PATH=/MLLab101 npm run build && BASE_PATH=/MLLab101 npx vite preview   # build as served on GitHub Pages
.venv/bin/python scripts/gen_fixtures.py   # regenerate scikit-learn/statsmodels reference values (setup: python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn statsmodels pandas umap-learn)
.venv/bin/python scripts/gen_digits.py     # regenerate the bundled 14×14 MNIST digits subset (digits.json + static/data/digits14.csv)
.venv/bin/python scripts/gen_fixtures_torch.py   # PyTorch/Keras reference values for the deep-learning chapter (needs torch + tensorflow in .venv; not run in CI)
node scripts/gen_tsne_shapes.ts         # rewrite static/data/tsne-*.csv (the high-dimensional t-SNE shapes the snippets download)
```

CI (`.github/workflows/deploy.yml`) runs check, lint, test and build. On `main` it then deploys `build/` to Pages.

## SvelteKit 3 specifics (differ from older docs and training data)

- Kit config lives in `vite.config.ts` inside `sveltekit({...})`. There is no `svelte.config.js`.
- The lib alias is `#lib` (Node subpath import, set in package.json), **not** `$lib`. Imports of `.ts` files need the
  extension: `import { t } from '#lib/i18n/index.ts'`. `.svelte` imports already have one.
- Param matchers are defined in one file, `src/params.ts`, via `defineParams` from `@sveltejs/kit/params`.
- `base` is gone from `$app/paths`. Always use the helpers in `src/lib/paths.ts` (`homeHref`, `chapterHref`,
  `moduleHref`, `switchLangHref`). They add the base path and the trailing slash (`trailingSlash = 'always'`). A new
  top-level route needs a helper there and a branch in `switchLangHref`.
- Every page is prerendered. Code that touches browser APIs (`requestAnimationFrame`, `localStorage`, `navigator`) must
  run in `$effect`/`onMount` or event handlers, never at component top level or in `onDestroy`.
- `SegmentedControl` values must be strings or numbers (use `'on' | 'off'`, not booleans).

## Architecture

- **Module = folder** `src/lib/modules/<chapter>/<slug>/` containing:
  - `meta.ts`: `order`, `title`, `summary` (both languages), optional `related`, typed with `satisfies ModuleMetaInput`.
  - `content.en.md` / `content.de.md`: mdsvex pages that import and place `Simulation.svelte`.
    - Write TeX as a JS string, `<Formula tex={String.raw`\hat{y}`} />`, because bare braces are Svelte expressions.
    - A bare `<` or `>` in prose breaks the mdsvex compile; write `&lt;` / `&gt;`.
    - Put a `<Formula>` on its own line: inline in a paragraph that has other backtick pairs, mdsvex reads it as code.
  - `Simulation.svelte`: owns all parameter state, including the mode switch (`fit.mode`: You / Algorithm).
    - Module-specific UI strings live in a local `{ en: {...}, de: {...} }` object.
    - Shared strings go in `src/lib/i18n/{en,de}.ts`; `de.ts` must have the same keys (`satisfies` enforces it).
  - `python.ts`: `(params) => string` template. The simulation renders `<PythonPanel code={python(...)} />`.
    - Snippets use scikit-learn (and numpy/pandas/matplotlib/statsmodels).
    - They embed the exact data shown, so Python reproduces the same numbers.
    - They must run both in Pyodide and in a normal install.
    - Deep-learning modules return `{ numpy, pytorch, keras }` (`FrameworkCode` in `lib/python/frameworks.ts`) instead:
      the panel shows tabs, and only the NumPy tab runs in the browser.
  - `Art.svelte`: decorative 240×120 tile SVG built from `src/lib/ui/art.css` and `art.ts`. It shows the finished
    picture at rest and a short animation on hover.
  - `regression/linear-regression` is the reference module to copy from.
  - Simulations mount step by step: `deferSimulations` (`src/lib/ui/deferPreprocess.ts`, in the Vite config) wraps every
    component tag on its own line in `content.*.md` (except Formula, TryThis, MnistCredit) in `<Deferred>`. After a
    client-side navigation the text shows at once and the simulations mount one per frame; the first, prerendered page
    load renders them directly (`defer.ts`). Keep each simulation's synchronous setup cheap anyway.
  - Simulation tags on their own line in `content.*.md` (all but Formula, TryThis, MnistCredit) are wrapped in
    `Deferred` by `lib/ui/deferPreprocess.ts`: after a client-side navigation the text shows first and the simulations
    mount one per frame. Keep their top-level computations cheap anyway (a slow one still freezes the page while it mounts).
- **`src/lib/modules/learningPaths.ts`**: the learning paths on the start page (ordered `chapter/slug` lists), checked
  against the registry at build time.
- **`src/lib/glossary/terms.ts`**: glossary terms (EN/DE definition, 1–3 explaining modules, see-also ids), shown at
  `/{lang}/glossary/`. Build-time checks reject unknown modules or terms. Add terms when a module introduces new ones.
- **`src/lib/modules/registry.ts`** discovers modules via `import.meta.glob`. Nav, chapter pages, prev/next links and
  prerender `entries()` all derive from it, so adding a module never touches routes. The chapters are fixed in
  `chapters.ts`; chapter tiles draw `src/lib/ui/ChapterArt.svelte`.
- **`src/lib/ml/`**: pure, UI-free TypeScript models with Vitest tests. Modules never inline model maths.
  - Every model follows `ModelSpec<P, D>` in `types.ts` (see `linearRegression` in `linreg.ts`):
    - `loss(params, data)` scores _any_ parameters, so manual and fitted ones are compared with the same function.
    - `fit(data)` is the closed form where one exists, otherwise an iterative fit run to convergence.
    - The optional `path(data, start)` returns every intermediate state, so the UI can animate the steps.
  - **The TS engine is never the source of truth.** Tests compare against scikit-learn/statsmodels values in
    `__fixtures__/sklearn.json`, generated by `scripts/gen_fixtures.py` and loaded through `testing.ts`
    (`fx`, `expectClose`). When you add a model, add fixture cases.
  - Randomness comes only from `createRng(seed)` in `rng.ts`, never `Math.random`.
- **`src/lib/data/`**: seeded synthetic datasets with neutral themes, rounded so that Python snippets can list them
  exactly:
  - `apartments.ts`: rent against size;
  - `synthetic.ts`: `blobs` (classes or clusters), `moons`, and `seasonalSeries`, a daily series with trend, yearly
    season, weekend effect and holidays, whose true parts are known;
  - `digits.ts`: `loadDigits()` lazily loads the bundled 14×14 MNIST subset (`DIGIT_SIDE`, `DIGIT_PIXELS`); snippets load the same table via `lib/python/digits.ts`.
  - `applications.ts`: loan applications for the explainability chapter (a noise column, a correlated pair, a group
    with a lower base rate and a proxy district). The chapter's shared model, its fit and the Python preamble live in
    `modules/explainability/model.ts`; its settings make sklearn grow exactly the app's trees.
- **`src/lib/viz/`**: copied from StatLab. `Chart` is a responsive SVG frame that passes `innerWidth/innerHeight` to a
  snippet. It hosts layer components that take d3 scales as props:
  - axes, Line, Area, RuleX/RuleY, Histogram, DensityCurve, IntervalStack, HoverLayer + Tooltip, Legend (HTML);
  - DraggableDots (1D) and DraggablePoints (2D), which handle pointer, touch and keyboard.
  - Scatter3D: a 3-D scatter the reader turns by dragging or with the arrow keys (orthographic, `project3d.ts`),
    with an optional line through the points and a `children(project)` snippet for extra marks.

  Svelte renders the SVG; d3 supplies only scales, shapes and maths. All primitives appear in the dev-only gallery
  `/dev/viz`.
  - DraggablePoints also works as a set of handles, through a function binding:
    `bind:points={() => handles, setHandles}`. The linear-regression module uses this for its draggable line.
  - ML layers:
    - `DecisionRegion`: class shading from a `probabilities(x, y)` function, plus the decision boundary.
    - `LossSurface`: log-spaced contours of a loss over two parameters, an optional path, and a pickable marker.
    - `TreeDiagram`: a `TreeNode` from `lib/ml/tree.ts` as node boxes (question or majority class, n, impurity,
      class bar); optional selection via `selected`/`onselect`.
    - DecisionRegion and LossSurface sample a grid with `sampleGrid` / `contourPaths` in `grid.ts`. d3-contour closes its polygons along the grid
      border, so iso-lines are clipped to just inside the plot.

- **`src/lib/ui/`**:
  - `Slider`, `NumberInput`, `SegmentedControl`, `Button`, `TryThis`, `Formula` (KaTeX), `ThemeToggle`.
  - `Scoreboard`: "you vs. the algorithm" bars for any metric. `higherIsBetter` is for accuracy-like scores;
    `yoursLabel`/`yoursColor` relabel the first bar while it shows the algorithm's current step; `bestLabel` renames the
    second bar (e.g. "Algorithm" when nothing is fitted), `matchedText=''` hides the "matched" note,
    and `showGap={false}` hides the "gap" note (for distance-like metrics).
  - `Stepper` (`stepper.svelte.ts`) and `PlayControls`: playback of a fit path for every step-by-step algorithm.
    - Call `stepper.load(path.length)` and render `path[stepper.index]`.
    - Call `pause()` on destroy.
    - With reduced motion, play jumps straight to the end.
- **`src/lib/python/`**: `PythonPanel` plus a single shared Pyodide Web Worker. `runner.ts` creates it lazily on the
  first Run click, and the Pyodide version is pinned in `pyodide.worker.ts`. Packages are loaded from the snippet's
  imports, and matplotlib figures come back as PNGs.
- **Theme**: CSS custom properties in `src/app.css`, light and dark (OS preference + `data-theme` toggle).
  - Never use raw hex in components.
  - Series colours, in fixed order: series-1 = blue = data / main series; series-2 = orange = the algorithm's model;
    series-3 = green = your manual model.

## Verifying UI changes

Build and preview (**restart `vite preview` after every rebuild**), or use `npm run dev`. Then use the headless-Chrome
helpers:

- `node scripts/screenshot.mjs <url> <out.png> "<js>" [waitMs]` runs JS in the page and saves a screenshot.
  - The JS runs inside an async function: it may `await` and must `return` a value. Use it to click buttons or to
    dispatch synthetic PointerEvents that test dragging.
  - It prints the return value and console messages.
  - Env: `W`/`H` window size, `HOVER=x,y`, `CDP_PORT` when running several at once. Use unique output file names.
- `node scripts/a11y-audit.mjs http://localhost:4173 dark $(find build/en build/de -name index.html | sed -e 's#build##' -e 's#index.html##')`
  runs an axe-core audit of all pages (`CDP_PORT` env to run several at once; in zsh, a list held in a variable needs
  `${=P}` to split into arguments). Run it for `light` and `dark` and keep it at zero violations. Text colours must
  use text tokens (`--ink`, `--ink-2`, `--series-1-ink`, `--series-2-ink`, `--code-*`), never raw series colours.

Check both languages, both themes and a narrow width (`W=500`).

## Subagents

Prefer cheaper models for delegated work:

- Sonnet: implementing a module that follows the reference module, and writing EN/DE content.
- Haiku: fixtures boilerplate and consistency checks (i18n keys, links).

Keep `lib/ml` API design and ML-correctness review in the main session.

## Git

Commit after each finished step (a phase item or a module), once `check`, `lint` and `test` pass.
