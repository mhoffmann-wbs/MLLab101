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

<TryThis>

- With **SES**, set α close to 0 and then close to 1. What does the fitted line do in each case, and why can SES never follow the up and down of the year?
- Switch to **Holt** and let the algorithm fit. It picks a large α and β and its test MAE is worse than SES. Why does a trend without a season do badly here?
- Switch to **Holt-Winters**. Set α and β small and find a γ by hand that beats SES on the SSE. Which value does the algorithm choose?
- Compare the test MAE of the three models, fitted by the algorithm. Which step brought the biggest gain, the trend or the season?
- Look at your own SSE and test MAE together. Can a setting have the lowest SSE and still not the lowest test MAE? Try it with Holt-Winters.

</TryThis>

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

The SSE the algorithm minimises is the sum of the squared one-step errors:

<Formula tex={String.raw`\sum_t (y_t - \hat y_t)^2`} />

All three models start from simple
start states computed from the first one or two years.

**Takeaway:** exponential smoothing is a weighted average whose weights fade geometrically, and each added piece (trend,
season) is smoothed in the same way. The best weights on the training data are found by a search, but a model that
lacks a pattern in the data cannot be rescued by its weights: here the season mattered more than any value of α.
