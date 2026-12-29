<script>
	import Simulation from './Simulation.svelte';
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

**Takeaway:** Models that rely on distances (k-NN, k-means, SVMs) or on gradient descent (linear models, neural
networks) depend on the units of their features. Scale the columns, and fit the scaler on the training data only.
Trees, which only compare a feature with a threshold, do not care.
