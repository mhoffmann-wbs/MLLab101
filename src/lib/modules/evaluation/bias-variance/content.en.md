<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

You train a model on 15 cars and get a curve. Is that curve _the_ answer? No: with another 15 cars, measured on another
day, you would get a slightly different curve. One training set is partly luck. To judge a model, imagine that you could
repeat the whole exercise many times with fresh data from the same world, and ask two questions. **On average, is the
curve in the right place?** (If not, the model has **bias**.) **How much does it move from one training set to the
next?** (That is its **variance**.)

Here the world is known: the true fuel curve is a parabola, and every measurement adds noise with a standard deviation of
0.35 l/100 km. The model is a polynomial of the degree you choose. Twenty training sets are ready, and each click on
**New training set** reveals the next one. Its fitted curve joins the faint orange ones, and the bold green curve is
their average. The dashed line is the truth.

<Simulation />

In the **You** mode, start at degree 0 (a flat line at the mean) and look at the green average: it is far from the dashed
truth, but the faint curves lie close together. That is high bias with low variance. Move to degree 7 and the picture
flips. In the middle the average hugs the truth, but each single curve swings wildly, most of all at the edges, so the error on new cars is large. The expected
error on a new car adds three parts: **bias²**, how far the average curve is from the truth; **variance**, how far a
single curve strays from the average; and the **noise**, which no model can predict.

Switch the **View** to _Learning curve_ to see what more data does: for your degree, it plots the average error on the
training points and on new data against the size of the training set.

Now switch to **Algorithm**. It sweeps the degree from 0 to 7, fits all twenty training sets at each degree and adds a
point to the chart: bias² falls, variance rises, and their sum, the expected error, is U-shaped. The last step jumps to
the degree with the lowest expected error.

In the fuel example the truth is itself a parabola, so from degree 2 on the bias is gone. Real curves are rarely that
kind. The second example, **Fast charging (corner)**, uses a phone on a fast charger: the charge climbs in a straight
line to 80 % in 40 minutes, then the charger slows down and the last 20 % creep up ever more slowly. That corner at
40 minutes is something no polynomial has, so every degree misses it a little, even on average. Bias² drops quickly up to
degree 3 and then stays well above zero. The best degree is the one where the remaining bias and the growing variance
balance, and its error is a mix of all three parts instead of almost pure noise.

<TryThis>

- Compare degrees 0, 2 and 7 with all 20 curves drawn. Which of them has the most bias, which the most variance, and which has the lowest total?
- At which degree does the variance start to explode? Look at the edges of the speed range first, then at the numbers.
- Read the noise bar at every degree. Can any degree get the expected error below it?
- Pick degree 2 in the _Learning curve_ view. Where do the two curves meet, and why at that height?
- Pick degree 7 in the _Learning curve_ view. How much data does it take until the training and the true error come close? What does it say about flexible models and small data?
- Switch to **Fast charging** and show all 20 curves at degree 3. Where does the green average miss the dashed truth? Does it get better at degree 5?
- In **Fast charging**, find the best degree. How large is its bias² compared with the noise? Compare with the best degree of the fuel example.
- In **Fast charging**, open the _Learning curve_ at degree 2. Does the error on new data come down to the noise line as n grows? What would help more: more data or another model?

</TryThis>

---

## The decomposition

Call the true curve f(x), the noisy measurement y = f(x) + ε with variance σ², and the fitted curve f̂(x), which depends
on the training set. Averaging over training sets (written E), the expected squared error at a new point is:

<Formula tex={String.raw`E\bigl[(y - \hat f(x))^2\bigr] = \underbrace{\bigl(E[\hat f(x)] - f(x)\bigr)^2}_{\text{bias}^2} + \underbrace{E\bigl[(\hat f(x) - E[\hat f(x)])^2\bigr]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}`} />

The numbers on the scoreboard average this over 41 points along the x-axis (speeds or minutes) and over the 20 training sets. In real life you do not know f,
so you cannot compute bias and variance this way. The idea still guides the practice: a model that is too simple
underfits (bias), one that is too flexible overfits (variance), and the best model sits in between. Cross-validation
estimates the total from data you actually have. And when the true curve is not in the model family, as with the corner
of the charging curve, the bias has a floor of its own: more data shrinks the variance, but only a different model can
remove that floor.

**Takeaway:** the error on new data is bias² plus variance plus noise. Flexibility trades the first for the second, and the noise is a floor nobody
can get below. More data shrinks the variance, which is why flexible models need a lot of it. When the truth lies outside the model family, the bias never reaches zero,
and the best model accepts a little of it.
