<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

How many bikes will be rented next month? A simple answer is a **weighted average of the past**, where recent months
count more than old ones. A single number, the _smoothing weight_ α between 0 and 1, sets how fast the past is
forgotten: the month k steps back gets the weight α(1−α)<sup>k</sup>. With α near 1 only the latest month matters. With
α near 0 the average reaches far back and moves slowly. This is **simple exponential smoothing** (SES).

Two extensions add more states that are smoothed the same way: **Holt's method** adds a _trend_ (weight β), and
**Holt-Winters** adds a yearly _season_ (weight γ). The series here is eight years of monthly bike rentals. The last
12 months, 2024, are held back as a test window.

In the **You** mode, pick a model and move the sliders. The line shows what the model predicted for each month one
step ahead, using only the months before it. The dashed line to the right is the forecast for 2024, with the test
values as hollow dots. The scoreboard shows the **SSE**, the sum of squared one-step errors on the training months,
because that is what the weights are fitted to. The test MAE (the average miss on 2024) appears below it.

<Simulation />

In the **Algorithm** mode the weights are found by minimising the SSE. Press the button to watch the search for α:
the algorithm tries every α from 0 to 1 (with β and γ held at their best values), and the small chart traces the SSE
as the fitted line changes. It ends at the lowest point.

---

## A season that grows

In the example **Growing season**, the scheme expands into new districts (the same series as in the decomposition
module). Rentals climb from about 15 to about 70 thousand a month, and the summer swing grows with them: it is about
42 % above the trend every July, about 8 thousand in 2017 and about 29 thousand in 2024. Here you compare two
Holt-Winters models. Both start from the same start states, which statsmodels computes from a moving average over the
first five years.

**Holt-Winters +** keeps an additive season: one amount per calendar month, in thousands. Its start states put July at
+14 thousand, the average swing of the early years. The fit finds the lowest SSE (1405) at α = 1, β = 0 and γ = 0: the
season stays frozen at its early size, and the level jumps to every new month to make up the difference. One step ahead
that works tolerably well. Twelve steps ahead it does not: the forecast for 2024 continues from last December's level
and adds the small season again, so July comes out at 71 thousand while 96 thousand were rented. Test MAE: 15.0
thousand.

**Holt-Winters ×** keeps a multiplicative season: one factor per calendar month. The forecast is (level + trend) ×
factor, so the same factor gives a small swing on a low level and a large one on a high level. The fit chooses
moderate weights (α = 0.14, β = 0.08, γ = 0.11), puts July at ×1.47 (+47 %, the truth is +42 %) and halves the SSE to 687. The 2024 forecast follows the summer: July 100 against 96 rented, test MAE 4.2 thousand.

<TryThis>

- With **SES**, set α close to 0 and then close to 1. What does the fitted line do in each case, and why can SES never follow the up and down of the year?
- Switch to **Holt** and let the algorithm fit. It picks a large α and β and its test MAE is worse than SES. Why does a trend without a season do badly here?
- Switch to **Holt-Winters**. Set α and β small and find a γ by hand that beats SES on the SSE. Which value does the algorithm choose?
- Compare the test MAE of the three models, fitted by the algorithm. Which step brought the biggest gain, the trend or the season?
- Look at your own SSE and test MAE together. Can a setting have the lowest SSE and still not the lowest test MAE? Try it with Holt-Winters.
- In **Growing season** with **Holt-Winters +**, raise γ so that the season can grow. What happens to the July value in the readout, to the SSE and to the test MAE? Why is the algorithm not tempted?
- Switch to **Holt-Winters ×** and leave the sliders where they start. How does your test MAE compare with the best additive fit?

</TryThis>

---

## Key formulas

Simple exponential smoothing keeps one number, the level ℓ, and updates it with each new observation:

<Formula tex={String.raw`\ell_t = \alpha\, y_t + (1-\alpha)\,\ell_{t-1}, \qquad \hat y_{t+1} = \ell_t`} />

Unrolling the recursion shows the weights: the observation k steps back counts with

<Formula tex={String.raw`\ell_t = \sum_{k=0}^{\infty} \alpha (1-\alpha)^k\, y_{t-k}`} />

Holt's method adds a trend b that is smoothed from the change of the level:

<Formula tex={String.raw`\ell_t = \alpha\, y_t + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad b_t = \beta(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1}`} />

Holt-Winters (additive) also keeps one seasonal value for each month of the year, with period m = 12:

<Formula tex={String.raw`\ell_t = \alpha (y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad s_t = \gamma (y_t - \ell_{t-1} - b_{t-1}) + (1-\gamma)\, s_{t-m}`} />

The forecast h months ahead continues the trend and repeats the season of that month:

<Formula tex={String.raw`\hat y_{n+h} = \ell_n + h\, b_n + s_{n+h-m\,(\lceil h/m \rceil)}`} />

With a multiplicative season, the updates divide by the season where the additive ones subtract it:

<Formula tex={String.raw`\ell_t = \alpha \frac{y_t}{s_{t-m}} + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad s_t = \gamma \frac{y_t}{\ell_{t-1} + b_{t-1}} + (1-\gamma)\, s_{t-m}`} />

The forecast multiplies the continued trend by the factor of that month:

<Formula tex={String.raw`\hat y_{n+h} = (\ell_n + h\, b_n)\, s_{n+h-m\,(\lceil h/m \rceil)}`} />

The SSE the algorithm minimises is the sum of the squared one-step errors:

<Formula tex={String.raw`\sum_t (y_t - \hat y_t)^2`} />

In **Steady growth**, all three models start from simple start states computed from the first one or two years. In
**Growing season**, both models start from statsmodels' heuristic start states, computed from a moving average over the
first five years.

**Takeaway:** exponential smoothing is a weighted average whose weights fade geometrically, and each added piece (trend,
season) is smoothed in the same way. The best weights on the training data are found by a search, but a model that
lacks a pattern in the data cannot be rescued by its weights: here the season mattered more than any value of α. And
when the swing grows with the level, the season has to be a factor, not an amount.
