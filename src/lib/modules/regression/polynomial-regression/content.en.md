<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A car burns a lot of fuel crawling through traffic, the least at a moderate speed, and more again once air drag takes
over. Plot consumption against speed and you get a **U**, and no straight line can follow a U. The trick: add columns
for the squared speed, the cubed speed and so on. The model is still _linear in its coefficients_, so everything you
know about fitting lines carries over, but the curve it draws can bend. The highest power you allow is the
**degree**: degree 1 is a line, degree 2 a parabola, and every extra degree adds one more bend.

To keep the numbers readable the model works on **u = (speed − 80) / 50**, which maps 30 to 130 km/h onto −1 to 1.

In the **You** mode, choose a degree and tune one slider per coefficient. Filled dots are _training_ points, the data
the model may learn from. Rings are _test_ points, held back to answer one question: how well does the model do on
data it has never seen? Two scoreboards track both errors.

<Simulation />

Now switch to **Algorithm**. For each degree it finds the coefficients with the smallest training error. Drag the
degree up and watch two things. The curve hugs the training points ever more closely, so the training error only goes
down. But from degree 3 on, the test error climbs, and at high degrees it explodes: with 15 training points and 12
free coefficients the curve can pass through the points and swing wildly in between and beyond them. That is
**overfitting**: the model has memorised noise instead of learning the pattern. Press **Sweep** to watch it happen.

Two more examples sit behind the **Example** switch. **Fuel, 60 cars** is the same curve with four times as much data:
the training error still falls with the degree, but the test error now stays below 1 instead of exploding into the
millions, because 60 points pin even a high-degree curve down. Only at the edges, beyond the last points, does it still
flick away. **Phone charging** goes the other way. The battery charges fast and then ever slower, and no
low-degree polynomial bends like that: a straight line misses badly, and a parabola has to turn around, so it predicts
the charge going down again. Here a low degree **underfits**.

<TryThis>

- In the **You** mode, set the degree to 1 and find the best line. Then raise it to 2 and fix the curve. How far can you push the training error down?
- With degree 4, make the curve wiggle so it passes close to the training points. What happens to the error on new data?
- Can your hand-made smooth curve beat the algorithm on the test points? Which of the two scoreboards makes that possible?
- In **Algorithm** mode, find the degree with the lowest test error. Does it match the shape you would expect from the physics?
- Switch to **Fuel, 60 cars** and sweep again. How high does the test error get at degree 11 now, compared with 15 cars?
- Switch to **Phone charging** and fit degree 2. Where does the parabola turn around, and what does it predict after that? Which degree has the lowest test error?
- Sweep the degree to 11 and look at the largest coefficient. Why do overfitted curves need such huge coefficients?

</TryThis>

---

## Polynomial features and two errors

A polynomial of degree d is a linear model on the columns u, u², …, uᵈ:

<Formula tex={String.raw`\hat y = b_0 + b_1 u + b_2 u^2 + \dots + b_d u^d`} />

The fit minimises the error on the training set only. To judge it, compare with the error on held-out points:

<Formula tex={String.raw`\text{MSE}_{\text{train}} = \frac{1}{n_\text{train}}\sum_{i \in \text{train}} (y_i - \hat y_i)^2, \qquad \text{MSE}_{\text{test}} = \frac{1}{n_\text{test}}\sum_{i \in \text{test}} (y_i - \hat y_i)^2`} />

The training error can only fall as the degree grows, because a higher degree contains every lower one. The test error
falls first, then rises. The degree where it is lowest is the model that generalises best.

**Takeaway:** a flexible model can always fit the data you give it, so the training error says little. Judge a model by
its error on data it has not seen, and pick the flexibility where that error is smallest.
