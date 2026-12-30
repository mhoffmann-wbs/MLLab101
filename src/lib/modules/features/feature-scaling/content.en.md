<script>
	import Simulation from './Simulation.svelte';
	import ScalerGallery from './ScalerGallery.svelte';
	import ScalingKMeans from './ScalingKMeans.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Which flats are "close" to a flat you want to price? One that is 5 m² bigger but 6 km further out, or one that is 30 m²
bigger but just as far out? Some models have to answer that with a single number, and the answer depends on the
**units** you happen to measure in.

The model here is **5-nearest-neighbour regression**: the predicted rent of a flat is the mean rent of the five flats
closest to it. "Closest" is a straight-line distance over size in m² and distance in km. Size spans about 100 units and
distance only about 15, although both move the rent by about the same amount (roughly 900 € across their ranges). So
in the distance between two flats, a difference of one m² counts as much as one km, and size decides almost alone.
Measure the distance in metres instead, and it is the other way round.

In the **You** mode you first pick the unit of the distance column, **kilometres** or **metres**. That changes the
numbers in the data: 8.0 km becomes 8,000 m. Then you can **multiply the distance by s** on top. The slider is on a log
scale and starts at s = 1, the raw column. One unit of distance then counts as s m². The vertical axis shows
s × distance, the number the distance between flats actually uses. The dashed line reaches as far as the fifth
neighbour. With the axes stretched to fit, it is an ellipse: tall and narrow when size dominates and wide and flat when
distance does. Switch the axes to scale and it becomes a circle, the way the model sees it, and the flats squeeze into a thin band along the feature that counts less. Click any flat to make it
the query and see which neighbours it picks. The scoreboard shows the leave-one-out error of your choice (each
flat is predicted from the 39 others) against the one of the **StandardScaler**.

<Simulation />

In **Algorithm** mode the scaler chooses. **StandardScaler** subtracts the mean and divides each column by its standard
deviation, so that every feature has spread 1. For the distance between flats, this is the same as one particular s:
the ratio of the standard deviations, about 7. **MinMaxScaler** squeezes each column into [0, 1] and is equivalent to
another s, the ratio of the ranges. The curve shows the error for every s, with your s and both scalers marked. Both
land near the bottom of the valley, close to the best s on the grid. Neither knows anything about the rent. They just
make the columns comparable.

The second panel shows that scaling matters beyond distances. **Gradient descent** fits rent ~ size + distance, once on
the raw columns and once on standardised ones, each at 95 % of the largest learning rate that still converges. On raw
columns that limit is set by the large size column, and it is tiny. At that rate the distance weight and the intercept
barely move in 100 steps. On standardised columns the learning rate is thousands of times larger and the descent is
done in a few dozen steps.

<TryThis>

- In **You** mode, switch the distance from kilometres to metres. Which feature decides the neighbours in each case, and how does the picture change with the axes to scale?
- Find an s by eye that beats the raw distance in km (s = 1). Then compare your error with the StandardScaler's.
- Click a flat at the edge of the plot. Do the neighbours change when s goes from 1 to 7 (in km)? Which one is closer to a flat that is similar in both respects?
- In **Algorithm** mode, set your s to the StandardScaler value and to the MinMaxScaler value. Why are the errors almost equal?
- Press "StandardScaler", then switch the unit. Its s changes by a factor of 1000. Why do the neighbours stay the same?
- Run both descents and watch the table. Which weight of the raw run is still far from OLS after 100 steps, and why can't you just raise the learning rate?

</TryThis>

---

## Five scalers compared

Standardising is not the only way to put a column on a common footing. scikit-learn has five common tools for it, and
they differ most in what they do with a **skewed** column and with **outliers**. Below, all five work on one column: the
yearly income of 57 households, plus three very high incomes (265, 410 and 780 k€) that you can remove. Most incomes lie
between 20 and 80 k€, and the right tail is long.

The chart shows the chosen scaler as a **transfer curve**: income goes in on the horizontal axis, the scaled value comes
out on the vertical axis. Below the curve is the histogram of the raw incomes, to its right the histogram of the scaled
values. If the curve is a straight line, the scaler only shifts and stretches, and the histogram keeps its shape on a new
axis. If the curve bends, the shape itself changes. Use the slider to follow one income through the curve. The dot rows
underneath show all five results at once, each on its own axis.

<ScalerGallery />

The first three scalers are **linear**: a shift and a stretch, x′ = (x − centre) / scale. They keep the order of the
values, the ratios of their differences and the shape of the histogram. They differ only in which centre and which scale
they take.

- **StandardScaler** subtracts the mean and divides by the standard deviation. The result has mean 0 and standard
  deviation 1. Both statistics are pulled by outliers: with the three high incomes the standard deviation is about
  110 k€, the bulk of the households crowds into a narrow band around −0.25, and the highest income lands at 6.5. It is
  the default for roughly symmetric features without extreme values.
- **MinMaxScaler** maps the smallest training value to 0 and the largest to 1. Those two are the most extreme values in
  the column, so a single outlier sets the scale for everyone: with the 780 k€ household, the middle half of the incomes
  shares 3 % of the range. New values outside the training range land outside [0, 1]. Use it for features that have
  natural bounds (pixel intensities, percentages) or when a model expects inputs in a fixed interval.
- **RobustScaler** uses statistics that a few outliers cannot move: it subtracts the median and divides by the
  interquartile range IQR = Q₇₅ − Q₂₅. The middle half of the data always spans exactly one unit, whatever happens in
  the tails. The outliers stay outliers (780 k€ lands at about 33): RobustScaler does not remove or cap them, it only
  stops them from setting the scale for everybody else.

The other two are **non-linear**. They change the shape of the distribution, and that is their purpose.

- **QuantileTransformer** replaces each value by its rank: x′ is the share of training values below x, the empirical
  cumulative distribution function. The output is spread evenly over [0, 1], whatever the input looked like. With
  `output_distribution="normal"` the ranks are passed through the inverse normal CDF, and the histogram becomes a bell
  curve. Outliers lose all their weight: 780 k€ is simply "the largest value", one rank above 410 k€. The price is that
  equal steps in x′ are equal steps in rank, not in income. The transform stretches dense regions, squeezes sparse ones
  and distorts distances. Values beyond the training range are clipped to 0 and 1 (with normal output to ±5.2, where
  the smallest and largest training values also land).
- **PowerTransformer** applies a power function to every value and then standardises. Yeo–Johnson (the default) also
  handles zero and negative values. Box–Cox needs strictly positive data. The exponent λ is fitted by maximum likelihood,
  so that the result is as close to a normal distribution as a power can make it. For a right-skewed column λ comes out
  below 1 (here about −0.5, or −0.8 with the three high incomes), and the power compresses the right tail much like a
  logarithm, which is the case λ = 0. The curve is smooth and keeps the order. The highest incomes stay the highest
  but are pulled in, from 780 k€ to about 2.4 standard deviations.

**Which one?** For distance-based models and gradient descent on well-behaved features, StandardScaler is the safe
default. If a feature has a few extreme values you want to keep, use RobustScaler. MinMaxScaler is for bounded features
and models that need a fixed input range. PowerTransformer is for strongly skewed features in models that work best with
roughly normal inputs, such as linear models and Gaussian naive Bayes. Reach for QuantileTransformer when only the order
of the values can be trusted, accepting that it distorts distances. Trees need none of them. Whichever you choose, it
learns its statistics in `fit`, so fit it on the training rows only, ideally inside a pipeline.

<TryThis>

- Keep the three highest incomes and compare StandardScaler with RobustScaler. How wide is the middle half of the incomes
  on each scaled axis? Now remove the three. Which of the two changes more, and why?
- Choose MinMaxScaler and follow 100 k€. Where does it land with and without the three high incomes?
- Choose QuantileTransformer. What does the histogram on the right look like, and what is left of the gap between 410 and
  780 k€? Switch the output to normal.
- Choose PowerTransformer and switch between Yeo–Johnson and Box–Cox. Why are λ and the curve almost the same for this
  column?
- Look at the dot rows. Which scalers keep the shape of the column, and which change it?

</TryThis>

---

## Scaling and clustering

K-Means groups rows by the same kind of straight-line distance as k-NN, so the units decide here too, and the
result is not a slightly worse error but a different grouping. Below are 60 flats: 30 in the centre, about 1.5 km out,
and 30 in a suburb, about 8 km out. Their sizes are spread evenly from 35 to 135 m² in both places. K-Means looks for
two clusters, and it does not know which flat is where.

With the distance in km (s = 1), the size column spreads about eight times as much as the distance column. K-Means
cuts the flats into small and large, the border runs vertically through the plot, and centre and suburb are mixed in
both clusters (adjusted Rand index about 0). Measure the distance in metres (s = 1000) and the border lies horizontal:
centre against suburb, an agreement of 1. Move the slider to find where the clusters flip.

<ScalingKMeans />

The flip comes at s ≈ 7.4. StandardScaler (s ≈ 8.4) and MinMaxScaler (s ≈ 10.6) both land on the right side, but not
by much. That is no accident of this data. After standardising, every column has spread 1 and the same say in the
distance. Cutting the evenly spread size column in half still removes three quarters of its spread, while cutting at
the gap between centre and suburb removes almost all of the distance's. K-Means takes the cut that lowers the inertia
more, and location wins only narrowly. A scaler makes the columns comparable; it does not know which column holds the
groups. If you know that location matters more, weigh it more, or leave the size out of the clustering.

<TryThis>

- Press "km (s = 1)" and "metres (s = 1000)". Which feature decides the clusters each time, and how does the border lie?
- Move the slider slowly up from 1. Do the clusters change gradually or all at once, and why?
- Press "StandardScaler" and then "MinMaxScaler". How far is each from the flip?
- Look at the centre squares at s = 1: where do they sit on the distance axis, and what does that tell you about the two clusters?

</TryThis>

---

## The formulas

Standardising turns a column x with mean μ and standard deviation σ into z-scores; min-max scaling maps it to [0, 1]:

<Formula tex={String.raw`z = \frac{x - \mu}{\sigma} \qquad\qquad x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}`} />

A nearest-neighbour model compares rows by their distance. With the distance column multiplied by s, the distance
between two flats is

<Formula tex={String.raw`d = \sqrt{(\Delta\text{size})^2 + (s\,\Delta\text{distance})^2}`} />

Standardising corresponds to s = σ<sub>size</sub> / σ<sub>distance</sub> (the mean cancels in differences), and min-max
scaling to s = range<sub>size</sub> / range<sub>distance</sub>. For gradient descent on the MSE, the learning rate must
stay below 2 / λ<sub>max</sub>, where λ<sub>max</sub> is the largest eigenvalue of the matrix
(2/n) AᵀA with A = [1, x₁, x₂]. A column with large values makes λ<sub>max</sub> huge, and then the other weights
learn at a crawl.

The robust and the two non-linear scalers, with F̂ the empirical cumulative distribution function of the training
column and Φ⁻¹ the inverse of the standard normal CDF:

<Formula tex={String.raw`x' = \frac{x - \operatorname{median}}{Q_{75} - Q_{25}} \qquad\qquad x' = \hat F(x) \;\;\text{or}\;\; x' = \Phi^{-1}\big(\hat F(x)\big)`} />

Yeo–Johnson for x ≥ 0 (for x &lt; 0 it mirrors the formula with 2 − λ), and Box–Cox for x &gt; 0. Both are followed by
standardising:

<Formula tex={String.raw`\psi_\lambda(x) = \begin{cases} \dfrac{(x+1)^\lambda - 1}{\lambda} & \lambda \neq 0 \\[4pt] \ln(x + 1) & \lambda = 0 \end{cases} \qquad\qquad \psi^{\text{BC}}_\lambda(x) = \begin{cases} \dfrac{x^\lambda - 1}{\lambda} & \lambda \neq 0 \\[4pt] \ln x & \lambda = 0 \end{cases}`} />

**Takeaway:** Models that rely on distances (k-NN, k-means, SVMs) or on gradient descent (linear models, neural
networks) depend on the units of their features. Scale the columns, and fit the scaler on the training data only.
StandardScaler, MinMaxScaler and RobustScaler only shift and stretch. RobustScaler is the one that outliers cannot
hijack. QuantileTransformer and PowerTransformer also reshape a skewed column. Trees, which only compare a feature with
a threshold, do not care.
