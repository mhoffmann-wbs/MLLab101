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

---

## A season that grows

In the example **Growing season**, the scheme expands into new districts. The trend climbs from about 15 to about 70
thousand rentals a month, and the summer swing grows with it: in July 2017 it adds about 8 thousand to the trend, in
July 2024 about 29. In proportion it is the same swing every year, about 42 % above the trend in July.

The additive model has one value per calendar month, so it can only fit an average swing. The algorithm gives July
+18 thousand: too much for the early years, too little for the late ones. You can see it in step 2: the detrended July
values spread from small to large, one per year, and the average runs through the middle. The residual then carries
the season itself, upside down at the start (the summers come out about 7 thousand too high) and the right way up at
the end (about 7 thousand too low), with almost nothing in between. The residual looks like an hourglass, and its
lag-12 autocorrelation is 0.40, well outside the noise band.

Switch the model to **multiplicative (×)**. Now the season is a factor: each calendar month is a percentage above or
below the trend, and the same percentage gives a small swing on a low trend and a large one on a high trend. The
algorithm does the same four steps, but it divides by the trend instead of subtracting it, and it averages the ratios.
It finds July at +47 % (the truth is +42 %) and January at −40 % (truth −42 %). The residual shrinks from 25.3 to 6.3
(mean squared, in thousands squared), about the variance of the noise in this data (2.5² = 6.25), and the hourglass is
gone.

How do you tell in advance? Look at the swings: if they grow as the series climbs, the season is multiplicative. A
common alternative is to take the logarithm of the series first, since the log turns a product into a sum, and then
decompose additively.

<TryThis>

- In the **You** mode, get the residual to look like noise: no bars that rise and fall together, a lag-12 autocorrelation inside the noise band. How close does your mean squared residual come to the algorithm's?
- Keep your season good but make the trend too flat (both handles at the same height). What does the residual look like, and why is it not a yearly pattern any more?
- Look at the weights of the 2×12 moving average in the formula below. Why does a 12-month season need 13 weights, with ½ at both ends, instead of a plain average of 12 months?
- In the **Algorithm** mode, step through step 1. Why has the trend no values in the first and last 6 months?
- Switch on the true parts. Compare the algorithm's seasonal pattern with the true one: which months are off, and by how much? Why can they not match exactly?
- In **Growing season**, fit the additive model by hand as well as you can. Can you make the hourglass disappear by moving the trend or the twelve dots? Why not?
- Switch to **multiplicative (×)** and fit again: the trend line first, then the twelve percentages. How close do you get to the algorithm's 6.3?
- In the **Algorithm** mode, compare step 2 for the two models. Why do the July dots spread out in the additive model and line up in the multiplicative one?

</TryThis>

---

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

The multiplicative model is a product. Its seasonal factors average 1 (100 % of the trend), and the trend is the same
moving average:

<Formula tex={String.raw`y_t = T_t \cdot S_t \cdot R_t, \qquad \hat S_m = \bar r_m \Big/ \frac{1}{12}\sum_{j=1}^{12} \bar r_j, \qquad r_t = \frac{y_t}{\hat T_t}`} />

**Takeaway:** a series is trend plus season plus residual, and you can estimate the first two with simple averages.
When the season grows with the level, a multiplicative decomposition (a product instead of a sum) fits better. Methods
such as _STL_ cope with seasons that change over time and with the ends of the series.
