<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Rent depends on more than size. Distance to the city centre matters too, and a **multiple regression** uses both:
one weight per feature plus an intercept. With two features the model is no longer a line but a _plane_ through
the cloud of apartments.

Here is the catch. Bigger apartments tend to lie further out. If you look at size alone, each extra m² also means
"further from the centre", so the size slope soaks up part of the distance penalty. Adding the second feature
separates the two effects.

In the **You** mode you start with the size-only line you already know (distance weight 0). Bring the distance weight
in, and re-tune the other two weights as you go. The dots are shaded by distance, and the three parallel lines are
the model for 2, 8 and 14 km, which is how a plane looks from the side. The small chart plots predicted against
actual rent: the closer the dots lie to the diagonal, the better the model.

<Simulation />

Then switch to **Algorithm**. It starts from _your_ weights and runs gradient descent on all three at once. Watch the
size weight: it climbs from about 7.5 towards 11 as the distance weight takes over its share of the explanation.

The second example, **With building age**, adds a third feature. Three weights no longer fit into one picture, so each
feature gets its own panel: the line is the model's _partial dependence_ on that feature, with the other two held at
their average, and each dot is an apartment's rent minus what the other two features explain. Old buildings stand
mostly near the centre, so age and distance are tangled up in the same way as size and distance were.

<TryThis>

- Start with distance weight 0 and get the MSE as low as you can with size alone. Then lower the distance weight step by step. What must you do to the size weight and the intercept to keep improving?
- Find the combination that beats the size-only line by eye. How far from the fitted weights are you?
- The size-only slope is about 7.5 € per m², the fitted one about 11.3. Why is the size-only number too small? Think about which apartments are big and where they lie.
- Set the distance weight to a positive value, such as +20. What does the plane predict, and which dots punish you?
- Switch to **Algorithm** and press the button. In which order do the three weights settle? Try a learning rate of 0.5.
- Switch the example to **With building age**. You start without age (weight 0). Lower the age weight: what happens to the distance weight you need, and why?
- In the age example, let the algorithm run. Which two weights take longest to settle? Then try a learning rate of 0.5 and watch the MSE curve.

</TryThis>

---

## The model in two ways

With two features the prediction is a weighted sum:

<Formula tex={String.raw`\hat{y} = b_0 + b_1 x_1 + b_2 x_2`} />

Here x₁ is the size, x₂ the distance, and each weight is the change in rent per unit of its feature _while the other
feature stays fixed_. With many apartments and features, stack them into a matrix X (one row per apartment) and a
weight vector w:

<Formula tex={String.raw`\hat{\mathbf y} = X\mathbf{w} + b`} />

The loss is the same as before, the mean squared error over all n apartments:

<Formula tex={String.raw`\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - \hat y_i\bigr)^2`} />

Least squares has a closed-form answer here too, and gradient descent finds it by stepping against the gradient. As
before, the algorithm rescales each feature first, so one learning rate suits all weights.

**Takeaway:** each weight in a multiple regression is an effect with the other features held fixed, so adding a
feature can change the others' weights. A slope read off a single feature can hide the influence of a feature you left out.
