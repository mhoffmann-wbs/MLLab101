<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A regression model knows nothing about time. It sees a table of rows and columns and does not care which row came
first. To forecast with it, you turn the past into columns: yesterday's value (a **lag**, here _lag 1_), the value a
week ago (_lag 7_), the mean of the last 7 days (a **rolling mean**) and calendar columns such as the weekday. Each
day becomes one row, and the target is that day's value.

That gives you a one-day forecast. For the next 28 days you need a trick, the **recursive forecast**: predict
tomorrow, append the prediction to the series, use it as "yesterday" for the day after, and continue. Errors can
build up on the way.

The series is the daily number of zoo visitors (in hundreds) with a trend, a yearly season, a weekend effect and
holidays. The model sees everything before the last 56 days. The 28 days before the end are the validation window,
the last 28 days are the test window.

In the **You** mode you choose the columns. The solid line is your honest, recursive forecast. The dashed line is the
**one-step check on known data**: every prediction there is allowed to see the true previous days, which is what a
careless backtest does. Keep an eye on the gap between the two. Then try the trap, the mean of today and
yesterday, which contains today's value.

<Simulation />

In the **Algorithm** mode, a **greedy forward selection** picks the columns. It starts with nothing (the forecast is
the training mean) and in every step adds the one honest feature that lowers the validation error of the recursive
forecast the most. It stops when nothing helps any more. The test error then comes from refitting on train and
validation. The scoreboard compares it with the seasonal naive forecast, which simply repeats the last week.

A linear model can continue a trend, because a weight times a growing lag keeps growing. A regression tree cannot:
each leaf predicts the average of training days, so its forecast stays inside the range it has seen.

<TryThis>

- Switch on **mean of today and yesterday** (keep lag 1 on) and compare the one-step check with the honest forecast. Why is the check so good, and why can there be no forecast line?
- Switch the features off one by one and use only one. Which single feature gives the lowest test MAE? Does the answer change with the model?
- Pick the same features for the linear model and the tree. Which model handles the trend better, and where in the plot do you see it?
- Use only **lag 1** and look at the 28-day forecast. Why does the line drift away from the data the further it goes?
- Add **month** to your features. Does it help? Compare with what the algorithm chose.

</TryThis>

## The formulas

A lag feature shifts the series by k days:

<Formula tex={String.raw`x_{t}^{(k)} = y_{t-k}`} />

A rolling mean over the last w days uses only days before t:

<Formula tex={String.raw`m_t^{(w)} = \frac{1}{w}\sum_{j=1}^{w} y_{t-j}`} />

The recursive forecast replaces unknown future values by earlier predictions:

<Formula tex={String.raw`\hat y_{T+h} = f\bigl(\hat y_{T+h-1},\, \dots,\, \hat y_{T+h-7},\, \text{weekday}_{T+h}\bigr)`} />

The leaky version of the rolling mean includes the target itself, which you do not know when you forecast:

<Formula tex={String.raw`\tilde m_t^{(w)} = \frac{1}{w}\sum_{j=0}^{w-1} y_{t-j}`} />

**Takeaway:** lags and rolling means turn a forecasting problem into ordinary regression, but only features built from
the past are allowed. Judge a model by a recursive forecast on a window it has never seen. A backtest that feeds in the
true previous days, or a feature that touches today's value, looks far better than reality.
