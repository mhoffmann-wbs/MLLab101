<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Bigger apartments cost more rent, but by how much? A **linear model** answers with two numbers: a _slope_ (euros per
extra m²) and an _intercept_ (where the line starts). Training the model means finding the two numbers that make the
predictions miss the data as little as possible.

Before an algorithm does that, you do it. In the **You** mode, drag the two handles or use the sliders. Each square
shows one apartment's error, squared. The **MSE** (mean squared error) is the average area of those squares, and the
scoreboard compares it with the best line there is.

<Simulation />

Then switch to **Algorithm**. It starts from _your_ line and improves it with **gradient descent**: it checks in which
direction the MSE falls fastest and takes a small step that way, again and again. The learning rate sets the step size.

<TryThis>

- In the **You** mode, get your MSE within 1 % of the fitted model. Which was harder to find, the slope or the intercept?
- Make the line flat (slope 0) and move it up and down. Where is the MSE smallest? Compare that height with the average rent.
- Watch the squares while you tilt the line. Why does one far-away apartment matter more than several near ones?
- Switch to **Algorithm** and press the button. How many steps does it take until the line stops visibly moving?
- Set the learning rate to 0.5, then to 1.05. What happens to the MSE curve, and why does a too large step never arrive?

</TryThis>

## The loss and its minimum

The model predicts ŷ = b₀ + b₁x. The loss you have been minimising is the mean squared error:

<Formula tex={String.raw`\text{MSE}(b_0, b_1) = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - (b_0 + b_1 x_i)\bigr)^2`} />

For this one model there is a closed-form minimum (least squares):

<Formula tex={String.raw`b_1 = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}, \qquad b_0 = \bar y - b_1 \bar x`} />

Most models have no such formula, so they are trained like the algorithm above: start somewhere and repeatedly step
against the gradient, with learning rate η:

<Formula tex={String.raw`b \leftarrow b - \eta \, \frac{\partial\, \text{MSE}}{\partial b}`} />

The algorithm here first rescales the size to mean 0 and standard deviation 1, so one learning rate fits both
parameters. That is the first hint of why _feature scaling_ matters.

**Takeaway:** a model is a formula with adjustable numbers, and training means turning those numbers until the loss is
as small as possible. You can do it by eye; gradient descent does it by following the slope of the loss, one step at a time.
