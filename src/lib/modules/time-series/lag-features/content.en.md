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

---

## One model per day ahead: the direct forecast

The recursive forecast uses one model 28 times, so a small bias in the one-step model is applied over and over. The
**direct forecast** turns this around: it fits 28 separate models, one for every day ahead. The model for _h_ days
ahead is an ordinary regression whose target is a day and whose features are what was known _h_ days earlier: lags
and rolling means at the forecast origin, calendar columns of the target day. No prediction is ever fed back.

Switch the example to **Direct**. In the **You** mode you choose the features, and the green line is your recursive
forecast with them. In the **Algorithm** mode the 28 direct models are fitted one horizon at a time, and the orange
line grows day by day. The lower chart is a backtest that is less dependent on one lucky window: both strategies are
fitted once on 2023–2024, then forecast 28 days from every week of 2025, and the error is averaged per horizon.

With **lag 1** and **weekend** the one-step model puts a weight of 0.88 on yesterday. Applied 28 times, only
0.88²⁸ ≈ 3 % of the last known level is left, so the recursive forecast slides towards the long-run average of the
training years, which lies below the current, higher level. The direct model for 28 days ahead learns its weight on
the last known day straight from the data (0.87), and it stays near the current level. Test MAE: 7.75 recursive,
4.68 direct; in the backtest 24.5 against 8.7.

Direct is not always better. Every direct model sees the features only from the origin, so **lag 7** has the weekday
of the target only for _h_ = 1, 8, 15 and 22. With lag 1 and lag 7 the recursive forecast wins (backtest 6.6 against
10.3). With a good feature set (lag 7, mean of the last 7 days, weekend) the two are practically equal (5.1 and 5.2):
when the one-step model is good, there is little error to pile up.

<TryThis>

- Switch on **mean of today and yesterday** (keep lag 1 on) and compare the one-step check with the honest forecast. Why is the check so good, and why can there be no forecast line?
- Switch the features off one by one and use only one. Which single feature gives the lowest test MAE? Does the answer change with the model?
- Pick the same features for the linear model and the tree. Which model handles the trend better, and where in the plot do you see it?
- Use only **lag 1** and look at the 28-day forecast. Why does the line drift away from the data the further it goes?
- Add **month** to your features. Does it help? Compare with what the algorithm chose.
- **Direct** example: keep lag 1 and weekend and step through the Algorithm mode. How does the weight on lag 1 change from model 1 to model 28, and why does the weekend weight almost vanish for model 7?
- **Direct** example: use only **lag 1** and **lag 7**. Where in the error-by-horizon chart does the direct forecast dip, and why exactly there?
- **Direct** example: find a feature set where the two strategies are equally good in the backtest. What does that say about the one-step model?

</TryThis>

---

## The formulas

A lag feature shifts the series by k days:

<Formula tex={String.raw`x_{t}^{(k)} = y_{t-k}`} />

A rolling mean over the last w days uses only days before t:

<Formula tex={String.raw`m_t^{(w)} = \frac{1}{w}\sum_{j=1}^{w} y_{t-j}`} />

The recursive forecast replaces unknown future values by earlier predictions:

<Formula tex={String.raw`\hat y_{T+h} = f\bigl(\hat y_{T+h-1},\, \dots,\, \hat y_{T+h-7},\, \text{weekday}_{T+h}\bigr)`} />

The direct forecast fits one model per horizon h, each on the information of its origin T:

<Formula tex={String.raw`\hat y_{T+h} = f_h\bigl(y_{T},\, \dots,\, y_{T-6},\, \text{weekday}_{T+h}\bigr), \quad h = 1, \dots, 28`} />

The leaky version of the rolling mean includes the target itself, which you do not know when you forecast:

<Formula tex={String.raw`\tilde m_t^{(w)} = \frac{1}{w}\sum_{j=0}^{w-1} y_{t-j}`} />

**Takeaway:** lags and rolling means turn a forecasting problem into ordinary regression, but only features built from
the past are allowed. Judge a model by a recursive forecast on a window it has never seen. A backtest that feeds in the
true previous days, or a feature that touches today's value, looks far better than reality. For many days ahead you
can reuse one model recursively or fit one model per horizon; the direct way cannot pile up errors, the recursive way
keeps the weekly structure of its lags.
