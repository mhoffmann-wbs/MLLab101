<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Two plant varieties, A and B, have similar leaves: B tends to be a bit longer and wider, but the two clouds overlap, so
no line separates them perfectly. A good classifier should still say more than "A" or "B". It should say _how sure_ it
is. **Logistic regression** does that. It computes a linear score from the two leaf measurements and squeezes it through
the S-shaped **sigmoid** into a probability between 0 and 1: P(variety B).

The model has two parts. The line where the score is 0 is the **decision boundary**, where P = 50 %. The size of the
weights, ‖w‖, is the **steepness**: how quickly the probability climbs from "surely A" to "surely B" as you cross the
boundary. A small steepness gives a gentle ramp, a large one a nearly sharp step.

In the **You** mode, drag the two handles to place the boundary and set the steepness with the slider. The shading shows
P(B), and leaves on the wrong side of your boundary get a ring. The scoreboard shows two scores. **Accuracy** only counts
the leaves on the wrong side. **Log loss** also asks how confident the model was: a wrong answer given with 99 %
certainty costs far more than one given with 55 %.

<Simulation />

That is why steepness matters for log loss but not for accuracy. Turning it up leaves the boundary, and so every
prediction, unchanged. But it makes the model more confident everywhere, which pays off for the leaves it gets right
and costs a lot for those on the wrong side. The best steepness balances the two.

Switch to **Algorithm**. It starts from _your_ boundary and steepness and runs **gradient descent** on the log loss:
the boundary shifts and turns, the shading sharpens or softens, and the loss curve falls until it reaches the fitted
model.

The second example, **Three varieties**, needs more than one line. The model now computes one score per variety, and
**softmax** turns the three scores into probabilities that add up to 1. In the **You** mode you drag one centre per
variety: every point goes to the variety of its nearest centre, so each boundary lies halfway between two centres. That
is no trick: every model with three linear scores can be drawn this way. The three boundaries always meet in one point,
where all three varieties are equally likely.

<TryThis>

- In the **You** mode, place the boundary so that accuracy is as high as you can get it. Then set the steepness to 0.2 and to 8. What happens to accuracy, what to log loss?
- Find the steepness with the lowest log loss for your boundary. Is it closer to the fitted model's steepness than to 0.2 or 8?
- Set the steepness to the minimum. Log loss ends up near 0.69 (= ln 2), the score of a model that always says 50 %. Why?
- Start the algorithm from a bad boundary and from a good one. How many steps does each need until the loss curve is flat?
- Raise the learning rate towards 2. What changes in the loss curve?
- Switch the example to **Three varieties**. Move the centres until accuracy is as high as you can get it. Where do the centres end up compared with the clouds of points?
- In the three-variety example, add 5 to every intercept in your head. Which probabilities change? Look at the table: why does every column sum to 0?

</TryThis>

---

## From a score to a probability

The model computes a linear score and turns it into a probability with the sigmoid:

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2, \qquad P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}`} />

The boundary is z = 0. Multiplying all weights by a factor k changes the steepness but not the boundary. Training
minimises the **log loss** (also called cross-entropy), the average of the penalties −log of the probability the model
gave to the true class:

<Formula tex={String.raw`\text{log loss} = -\frac{1}{n}\sum_{i=1}^{n} \Bigl[\, y_i \log p_i + (1 - y_i) \log (1 - p_i) \Bigr], \qquad p_i = \sigma(z_i)`} />

There is no closed-form minimum. The gradient is pleasantly simple, the prediction error times the input, so gradient
descent (or Newton's method, which the fitted model uses) takes it from there:

<Formula tex={String.raw`\frac{\partial\, \text{log loss}}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)\, x_{ij}`} />

With K classes the model computes one score per class and replaces the sigmoid with **softmax**. With two classes
this is the same model as above, because only the difference of the two scores matters:

<Formula tex={String.raw`z_k = b_k + w_{k1} x_1 + w_{k2} x_2, \qquad P(y = k \mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}`} />

**Takeaway:** logistic regression is a line plus a probability. The line decides which class wins, the steepness decides
how sure the model is. Log loss rewards honest uncertainty where accuracy does not, and it is the quantity the algorithm
minimises.
