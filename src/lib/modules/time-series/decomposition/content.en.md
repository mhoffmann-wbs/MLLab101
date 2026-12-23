<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A city rental scheme counts how many bikes people borrow each month. The curve rises over the years and swings up and
down every summer and winter, so it is really three things at once: a **trend** (the long-run direction), a **season**
(a pattern that repeats every year) and a **residual** (what is left). If you take out the right trend and the right
season, what remains should look like noise.

In the **You** mode, take the series apart yourself. Drag the two handles of the trend line (first and last month), then
the twelve dots of the seasonal pattern, one per calendar month. The bottom panel shows what your model leaves over:
the series minus your trend minus your season. Two numbers tell you how you are doing: the spread of the residual, and
its autocorrelation at lag 12. If that is large, a yearly pattern is still hiding in the residual.

<Simulation />

Then switch to **Algorithm**. It does the **classical decomposition** in four steps: it smooths the series with a
centred moving average over one year (that is the trend), subtracts it, averages what is left for each calendar month
(that is the season) and keeps the rest as the residual. The data here is synthetic, so you can switch on the true parts
and see how close the method gets.

<TryThis>

- In the **You** mode, get the residual to look like noise: no bars that rise and fall together, a lag-12 autocorrelation inside the noise band. How close does your mean squared residual come to the algorithm's?
- Keep your season good but make the trend too flat (both handles at the same height). What does the residual look like, and why is it not a yearly pattern any more?
- Look at the weights of the 2×12 moving average in the formula below. Why does a 12-month season need 13 weights, with ½ at both ends, instead of a plain average of 12 months?
- In the **Algorithm** mode, step through step 1. Why has the trend no values in the first and last 6 months?
- Switch on the true parts. Compare the algorithm's seasonal pattern with the true one: which months are off, and by how much? Why can they not match exactly?

</TryThis>

## The model and its three parts

The additive model says the series is a sum:

<Formula tex={String.raw`y_t = T_t + S_t + R_t`} />

For monthly data with a yearly season, the classical method estimates the trend with a 2×12 moving average. It
averages 13 neighbouring months and counts the two outer ones half, so that the window is symmetric around month t and
spans exactly one year without favouring any calendar month:

<Formula tex={String.raw`\hat T_t = \frac{1}{12}\left(\tfrac12 y_{t-6} + y_{t-5} + \dots + y_{t+5} + \tfrac12 y_{t+6}\right)`} />

The seasonal index of a calendar month is the average detrended value of that month, centred so that the twelve
values sum to zero:

<Formula tex={String.raw`\hat S_m = \bar d_m - \frac{1}{12}\sum_{j=1}^{12} \bar d_j, \qquad d_t = y_t - \hat T_t`} />

The residual is what is left:

<Formula tex={String.raw`\hat R_t = y_t - \hat T_t - \hat S_t`} />

**Takeaway:** a series is trend plus season plus residual, and you can estimate the first two with simple averages.
When the season grows with the level, a _multiplicative_ decomposition (a product instead of a sum) fits better, and
methods such as _STL_ cope with seasons that change over time and with the ends of the series.
