<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Before you reach for a clever model, ask what a simple rule achieves. "Next month will be like this month" or "next
month will be like the same month last year" take no training at all, yet they are surprisingly hard to beat. These
**baselines** are the yardstick: a model that cannot beat "same as last year" is not worth its complexity.

The chart shows a city's monthly bike rentals from 2017 to 2023. The last year, 2024, is the **test window**: it comes
_after_ the training data in time, and a forecast is judged only on data it has not seen. In the **You** mode, draw your
own forecast for the twelve months of 2024 by dragging the handles. The values of 2024 stay hidden until you press
**Reveal 2024**. Then the scoreboard compares your **MAE** (the average miss) with the best of the four rules below.

<Simulation />

Now switch to **Algorithm**. It plays the four baselines one after another, each a one-line rule:

- **Naive** repeats the last value.
- **Mean** predicts the average of the whole training period.
- **Drift** draws a straight line from the first to the last training value and extends it.
- **Seasonal naive** repeats the same month of last year.

The table scores all four on the test window with four error measures. MAE and RMSE are in the unit of the data (RMSE
punishes big misses harder). MAPE is the error as a percentage of the actual value. MASE divides the MAE by how well
"same month last year" did _on the training data_, so it has no unit: below 1 means better than that rule was in
training, above 1 worse. The best value in each column is marked.

---

## A daily series: same day last week

Switch the example to **Bakery, daily**. The bakery sells loaves every day, and the week shapes the numbers: Monday is
the quietest day, Saturday is market day. The season is now a week, m = 7, and the test window is two weeks, so the
seasonal naive forecast repeats last week twice. Naive copies a Sunday onto every day, and mean and drift ignore the
week as well: all three miss by 22 to 25 loaves a day. Same day last week misses by 5.7 (MASE 0.73).

This rule is hard to beat. The obvious improvement is to average several weeks, weekday by weekday, to smooth out the
noise. Here it makes things worse: the average of the last two weeks misses by 8.1, the average of the last four by 12.0.
The bakery's level wanders (it dipped in early October and then climbed by about 50 loaves a day), and an average of
older weeks lags behind it. When the level moves more from week to week than the single days scatter around it, the
latest week carries most of the information. The Python snippet prints the four-week average next to the baselines.

<TryThis>

- In the **You** mode, draw a forecast that beats the seasonal naive MAE. What did you copy from the past, and what did you add?
- Which baseline wins, and why? Look at where the series repeats itself and what the other three rules ignore.
- Why does drift do badly here, although the series clearly rises? Think about where the line ends up in December 2023, and about the seasonal swing it does not know.
- Imagine a series that sometimes comes close to 0. Why would MAPE explode, and what would you report instead?
- In **Bakery, daily**, draw the average of the last two or three weeks for each weekday. Does it beat last week? What would have to be different about the bakery for averaging to help?
- Why does naive do so badly on the bakery, although yesterday is the most recent value? Which day of the week does it copy?
- Why must the test window come after the training data? What would be wrong with picking twelve random months as the test set?

</TryThis>

---

## The four forecasts and the four errors

With training values y₁, …, yₙ, forecast horizon h and season length m (12 months for the bikes, 7 days for the bakery), the forecasts are below. The rounding up, ⌈h/m⌉, makes the seasonal naive forecast repeat the last season as often as
the horizon needs:

<Formula tex={String.raw`\hat y^{\text{naive}}_{n+h} = y_n, \qquad \hat y^{\text{mean}}_{n+h} = \bar y, \qquad \hat y^{\text{drift}}_{n+h} = y_n + h\,\frac{y_n - y_1}{n - 1}, \qquad \hat y^{\text{seasonal}}_{n+h} = y_{n+h-m\lceil h/m\rceil}`} />

On the test values y with forecasts ŷ for T steps:

<Formula tex={String.raw`\text{MAE} = \frac1T\sum_t |y_t - \hat y_t|, \qquad \text{RMSE} = \sqrt{\frac1T\sum_t (y_t - \hat y_t)^2}, \qquad \text{MAPE} = \frac1T\sum_t \frac{|y_t - \hat y_t|}{|y_t|}`} />

<Formula tex={String.raw`\text{MASE} = \frac{\text{MAE}}{\frac{1}{n-m}\sum_{t=m+1}^{n} |y_t - y_{t-m}|}`} />

**Takeaway:** the simplest rule that respects the pattern in the data, here "same month last year" or "same day last week", sets the bar. Always
score forecasts on a window that lies after the training data, and report an error against a baseline, not alone.
