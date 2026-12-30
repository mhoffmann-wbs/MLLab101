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

---

## Automatic changepoints

The real Prophet does not ask you where the trend bends. In the example **Automatic changepoints** it places 25
candidate changepoints evenly over the first 80 % of the history (here the first 1006 days; the last 90 are held out)
and gives each one a slope change δ. With 25 free slope changes, least squares would bend the trend at every wiggle of
the data. So Prophet adds a penalty: a Laplace prior on each δ, which in the fit is an **L1 penalty**, the same as in the
lasso. Its knob is the _changepoint prior scale_ τ. A small τ is a strong penalty.

Like the lasso, the penalty sets most δ exactly to zero, so it does the choosing for you. At τ = 0.5, the loosest value
Prophet's documentation suggests, 10 candidates stay active and the trend zigzags (trend error 1.09). At Prophet's
default **τ = 0.05** three remain: day 385 with +20.3 visitors (hundreds) per year, where the true bend at day 400 is
+21.9, and days 771 and 803 with −25.1 together, where the true bend at day 800 is −29.2. The trend error is 0.46, and
the forecast MSE on the held-out days is 19.4, close to the noise alone (16). The best τ for the trend is about 0.11
(error 0.42; six candidates, three of them small). Below τ ≈ 0.01 the penalty starts to remove real bends: at
τ = 0.001 only day 385 is left, the trend misses the slowdown after day 800, and the forecast MSE climbs to 61.

The trend error compares your fit with the true trend, which you only know because the data is made up. With real data
you would keep the default or choose τ by checking forecasts on held-out stretches (see time series cross-validation).
Prophet itself finds the same totals with a general-purpose optimiser, which does not land exactly on zero: at
τ = 0.05 it spreads the bend near day 400 over five candidates (+4.5, +8.0, +4.8, +2.6 and +1.0) instead of one.

<TryThis>

- Put a changepoint where the growth visibly changes. Does the MSE of your line drop? Compare it with the algorithm's
  score for the same changepoint days.
- Add yearly terms one at a time. How many do you need before the summer hump looks right?
- Compare one weekly term with three. Why does the weekend jump need several terms, while a single wave cannot make it?
- Put a changepoint in the wrong place, for example in the first months. What does the algorithm do with it?
- Step to the end in **Algorithm** mode and look at the forecast. Why does it keep the last slope of the trend, and
  what would you need to know to trust it?
- In **Automatic changepoints**, move τ from 0.5 down to 0.001 and watch the stems. Which candidates switch off first,
  and which one survives longest?
- Press **Prophet's default**. Which days stay active, and how close are they to the true bends at day 400 and day 800?
- Run the sweep in **Algorithm** mode. Where does the trend error have its lowest point, and from which τ on does the
  forecast MSE climb?

</TryThis>

---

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

With automatic changepoints the slope changes get an L1 penalty, and only they do. With n training days, a history of
T years, the largest value y<sub>max</sub> and the noise variance σ², Prophet's prior scale τ amounts to a lasso
penalty α:

<Formula tex={String.raw`\frac{1}{2n}\sum_t \bigl(y_t - \hat y_t\bigr)^2 + \alpha \sum_j |\delta_j|, \qquad \alpha = \frac{\sigma^2\, T}{n\, y_{\max}\, \tau}`} />

**Takeaway:** a forecasting model can be a plain regression on well-chosen columns for trend, seasons and holidays. The
real Prophet puts priors on the slope changes and the Fourier coefficients, which acts like a ridge or lasso penalty,
and it places many candidate changepoints by itself and lets the penalty switch most of them off. In the first example you chose a
few by hand and used plain least squares, which is why a wrongly placed changepoint can hurt; in the second the penalty
chose them.
