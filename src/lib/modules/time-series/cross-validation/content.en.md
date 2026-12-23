<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

How well will a forecasting model do next year? You can only find out on months the model has not seen. One split gives
you one number, and that number depends on which year you happened to test on: a good year, a freak year, a year with a
heat wave. **Cross-validation** repeats the split several times and averages the scores.

For a time series there is one extra rule. The folds must respect time: you always **train on the past and test on the
months that follow**, never the other way round. A model that has seen next summer will look brilliant at predicting it.

Here are 96 months of bike rentals and two models: _seasonal naive_ (repeat the same month of last year) and
_Holt-Winters_ (level, trend and season, refitted on each training window). In the **You** mode, cut the series yourself:
the left handle ends the training window, the right one ends the test window. Both models forecast your test months and
you see their errors (MAE, the average miss in thousand rentals).

<Simulation />

Then switch to **Algorithm**. `TimeSeriesSplit` makes the folds for you: the test windows are the last months of the
series, and each fold trains on everything before its test window. With an **expanding** window the training data grows
fold by fold. With a **sliding** window only the most recent months are used, so the model forgets the old past. A
**gap** leaves out the months between training and test. Each fold fits both models, scores them and adds a row to the
table; at the end you get the mean and the spread of the scores, and a winner. The toggle at the top shows what
_shuffled_ folds would do instead.

<TryThis>

- In the **You** mode, move the end of the test window to five different places. How far does the Holt-Winters MAE move, and how does it compare with the cross-validation mean?
- Switch between **Expanding** and **Sliding**. Which gives more stable scores across folds here, and why? Think about what the series does over time and how much of the old data still helps.
- Set a gap of 3 or 6 months. What does the gap protect you against if your features peek a few steps ahead, for example a rolling mean that includes the current month? Does the forecast error get better or worse?
- How many folds can you afford with 96 months and a 12-month horizon? Raise the folds to 6 and look at the first training window.
- Turn on the shuffled k-fold layout. Count the red cells in one fold: why are those months a problem, and why is the score of such a split not an honest estimate for next year?

</TryThis>

## The folds and the score

Let the series have n months, h the test size and g the gap. For fold i, with the test window starting at month s<sub>i</sub>:

<Formula tex={String.raw`\text{train}_i = [0,\; s_i - g), \qquad \text{test}_i = [s_i,\; s_i + h)`} />

With a sliding window of length w the training set shrinks to the last w months before s<sub>i</sub> − g. The test windows
do not overlap and sit at the end of the series. The cross-validation score is the mean of the fold scores:

<Formula tex={String.raw`\text{MAE}_i = \frac{1}{h}\sum_{t \in \text{test}_i} \lvert y_t - \hat y_t \rvert, \qquad \text{CV} = \frac{1}{K}\sum_{i=1}^{K} \text{MAE}_i`} />

The forecast ŷ for a test month is made from the end of the training window, so a month that is j steps after the
training data is a j-step-ahead forecast (plus the gap).

**Takeaway:** a single split is a lucky or unlucky draw; cross-validation averages several draws and shows their
spread. For time series, build the folds in time order, so that the training data is always older than the test data,
and use a gap if your inputs look ahead. Shuffled folds look more convenient and give scores that are too good.
