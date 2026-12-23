<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A zoo wants to know how many visitors to expect next quarter. Its daily counts show growth that speeds up and slows
down, a big summer hump, busy weekends and quiet days around New Year and Christmas Eve. **Prophet**, the forecasting
library, treats such a series as a regression with hand-made columns: a bendable **trend**, smooth **yearly** and
**weekly** waves made of sines and cosines, and one bump per **holiday**. The parts simply add up.

In the **You** mode you build that model part by part. First bend the trend: drag the knots of the line and add
_changepoints_ where the growth changes. Then add yearly terms, one wave at a time, each with an amplitude (how tall)
and a phase (where it peaks). A single weekly term makes a smooth wave; the weekend jump needs several. Finally set the
size of the two holiday bumps. The small panels below show each part on its own, and the **MSE** over all 1096 days
tells you how well the sum fits.

<Simulation />

Switch to **Algorithm** and it fits all columns at once by least squares, using _your_ changepoint days. It reveals
the model in four steps: the trend alone, then with the yearly season, then with the weekly season, then with the
holidays. At the last step the model also looks 90 days beyond the data.

<TryThis>

- Put a changepoint where the growth visibly changes. Does the MSE of your line drop? Compare it with the algorithm's
  score for the same changepoint days.
- Add yearly terms one at a time. How many do you need before the summer hump looks right?
- Compare one weekly term with three. Why does the weekend jump need several terms, while a single wave cannot make it?
- Put a changepoint in the wrong place, for example in the first months. What does the algorithm do with it?
- Step to the end in **Algorithm** mode and look at the forecast. Why does it keep the last slope of the trend, and
  what would you need to know to trust it?

</TryThis>

## The model

The model adds three parts and some noise:

<Formula tex={String.raw`y(t) = g(t) + s(t) + h(t) + \varepsilon_t`} />

The trend _g_ is piecewise linear. It starts with a slope _k_ and, at every changepoint
_c<sub>j</sub>_, changes the slope by δ<sub>j</sub>. With _t_ in years:

<Formula tex={String.raw`g(t) = m + k\,t + \sum_{j} \delta_j \,\max(0,\, t - c_j)`} />

The seasonal part is a Fourier series with period _P_ (365.25 days for the year, 7 for the week). Every extra term
adds a faster wave:

<Formula tex={String.raw`s(t) = \sum_{k=1}^{K} a_k \sin\!\left(\frac{2\pi k t}{P}\right) + b_k \cos\!\left(\frac{2\pi k t}{P}\right)`} />

A sine and a cosine of the same frequency together are one wave with an amplitude and a phase:
_a_ sin _x_ + _b_ cos _x_ = _A_ sin(_x_ + φ), where _A_ = √(_a_² + _b_²). That is what your sliders set. Holidays are
indicator columns:

<Formula tex={String.raw`h(t) = \sum_i \beta_i \,\mathbf{1}[t \text{ is holiday } i]`} />

All of these are just columns, so the fit is ordinary linear regression.

**Takeaway:** a forecasting model can be a plain regression on well-chosen columns for trend, seasons and holidays. The
real Prophet puts priors on the slope changes and the Fourier coefficients, which acts like a ridge or lasso penalty,
and it places many candidate changepoints by itself and lets the penalty switch most of them off. Here you chose a few
by hand and used plain least squares, which is why a wrongly placed changepoint can hurt.
