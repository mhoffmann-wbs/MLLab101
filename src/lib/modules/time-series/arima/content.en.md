<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

The water level of a lake, measured every day, does not sit around a mean. It **wanders**: today's level is yesterday's
level plus a small change. **ARIMA** models such a series with three ideas, and its order (p, d, q) counts how often
each one is used:

- **AR(p)**, autoregression: today's value depends on the last _p_ values. Here: today's _change_ depends on the last
  few changes.
- **MA(q)**, moving average: today's value depends on the last _q_ surprises, the errors the model made on the days
  before.
- **I(d)**, integration: if the series wanders, take differences first, _d_ times, and model the changes instead of the
  level.

You choose the order by reading two charts. The **ACF** shows how strongly the series correlates with itself _k_ days
earlier. The **PACF** shows the same after removing what the days in between already explain.

In the **You** mode, work in two steps. First choose **d**: the plot shows the series after _d_ differences, with the ACF
and PACF below it. Then choose **p** and **q**. The model is fitted on the first 160 days and forecasts the last 20,
which it has never seen. The scoreboard compares the **BIC** of your model with the best model of an order search.
The BIC is a score for the fit that charges for every extra term, so lower is better. The small chart at the bottom
right shows the ACF of your residuals: if the model has taken out the structure, they look like noise and stay inside
the band.

<Simulation />

Then switch to **Algorithm**. It does not read charts: it fits every combination of p from 0 to 3 and q from 0 to 2 for
your d, one cell at a time, and scores each with BIC or AIC. The best cell is marked, and the chart shows its forecast.
One note: this app fits by _conditional least squares_ (it starts from the first values as given), while statsmodels
uses _exact maximum likelihood_. The two give slightly different coefficients; the Python snippet shows the
statsmodels numbers.

---

## A one-day echo: the MA(1)

In the example **Parcels (MA)**, a depot ships about 500 parcels a day. The number does not wander, but a surprise
carries over for one day: when the trucks are late, 60 % of the parcels left behind go out the next day, and after a
day with extra early pick-ups the next day is short by the same share. So each day is today's surprise plus −0.6 times
yesterday's, an MA(1) process.

Read it with **d = 0**. The ACF is −0.45 at lag 1 and then stays inside the band: it **cuts off** after lag 1. The PACF
**fades out** instead (−0.45, −0.29, −0.19, then inside). That is the mirror image of the lake, and it points to an
MA(1). If you go by the PACF alone, you might choose an AR(3): it needs three coefficients to imitate what a single MA
term says, and BIC charges for them (1522.5 against 1512.8 for ARIMA(0,0,1)). The fitted θ is −0.62, the same value
statsmodels finds.

Set **d = 1** and the ACF at lag 1 drops to −0.63. A value near −0.5 or below is the mark of **over-differencing**: the
series already returned to its mean, and the difference adds a factor (1 − B) to the MA part that no invertible model can
undo. statsmodels' ARIMA(0,1,1) puts θ at −0.999, right on the boundary; this app keeps MA terms a little inside it, so
it stops at −0.95 and the residuals still show −0.43 at lag 1.

The forecast shows how short the MA(1) memory is: for day 161 it adds −0.62 times the last surprise (506.6 parcels),
from day 162 on it is the mean, 499.3. So the test MAE over 20 days hardly differs between the models (26.9 against
27.3 for the mean alone). The BIC rewards the better one-day forecasts on the training days.

<TryThis>

- Look at the ACF with **d = 0**. Why does it hardly fall, even after 20 lags?
- Set **d = 1** and read **p** off the PACF: after which lag does it stay inside the band? Set p to that value and
  check the residual ACF.
- Set **d = 2**. What is the ACF at lag 1 now, and what does such a strongly negative value tell you about the series?
- In **Algorithm** mode, run the search with **BIC** and then with **AIC**. Do they pick the same model? Which one is
  larger?
- Compare the fitted φ with the true values in the table (0.5 and 0.3, for d = 1). How close does the algorithm get,
  and what does a third AR term come out as?
- Switch to **Parcels (MA)** with **d = 0**. Which chart cuts off and which fades out? Choose p and q from that, then
  compare your BIC with ARIMA(3,0,0), the model the PACF alone suggests.
- Still in **Parcels (MA)**, try ARIMA(0,0,0), the mean alone. Which residual stem gives it away?
- Set **d = 1** and fit ARIMA(0,1,1). Where does θ end up, and why is the lag-1 stem of the residuals still outside the
  band?

</TryThis>

---

## Differencing, ARMA and the BIC

Differencing replaces the series by its changes. After _d_ differences you call the result w:

<Formula tex={String.raw`w_t = y_t - y_{t-1} \quad (d = 1), \qquad w_t = (y_t - y_{t-1}) - (y_{t-1} - y_{t-2}) \quad (d = 2)`} />

The model for w is an ARMA(p, q) equation with a constant c, where ε are the surprises:

<Formula tex={String.raw`w_t = c + \phi_1 w_{t-1} + \dots + \phi_p w_{t-p} + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q}`} />

The BIC scores a fit by its likelihood L and charges for the k fitted numbers, with N observations:

<Formula tex={String.raw`\text{BIC} = -2 \log L + k \log N`} />

Reading rules for w: an **AR(p)** has a PACF that cuts off after lag _p_ and an ACF that fades out; an **MA(q)** has an
ACF that cuts off after lag _q_ and a PACF that fades out. BIC and AIC are comparable only between models with the same d
and the same observations, because differencing changes the data the likelihood is computed on.

**Takeaway:** ARIMA models a series as its own past plus its own past errors, after differencing away a wandering
level. The ACF and PACF narrow down the orders, an information criterion settles the rest, and the residuals tell you
whether anything is left. A difference too many shows up as a strongly negative lag-1 autocorrelation. For a series with a seasonal pattern, seasonal ARIMA adds the same three ideas at the season's
lag.
