<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A model always fits its training data better than anything else, so the **training error flatters** it. What you want to
know is the error on cars the model has never seen: the _true error_. The usual remedy is to hold some data back as a
**test set** and score the model there. But a test set is a sample too. Which cars happen to land in it changes the answer,
and with only a few test cars it changes it a lot.

Here you have 30 cars with their fuel consumption at different speeds, and a polynomial of the degree you choose. Because
the data are synthetic, the true error is known: it is the error that the model fitted on all 30 cars would make on new
cars. The question of this module is how well each way of estimating it comes close.

In the **You** mode you choose the test cars. Click cars to move them between training and test set, or press the random
split button, which draws six test cars and keeps the estimate as a dot. The model is fitted on the remaining cars, and the
dashed lines show how far each test car is from the curve. Every split adds a dot to the lower chart. Compare the dots
with the dashed line of the true error.

<Simulation />

In the **Algorithm** mode, **K-fold cross-validation** removes the luck of the draw. The 30 cars are cut into K blocks, the
_folds_. Each fold is the test set once, while the model is fitted on the other K − 1 folds. Press the run button and step
through the folds: each step highlights that fold's test cars, draws its fit (earlier fits stay as faint lines) and adds
its error as a bar. At the end the mean of the K bars is the estimate, and their standard deviation tells you how much the
folds disagree. With K = 30 every car is a test set of its own (_leave-one-out_).

The second example, **Choosing the degree**, uses the same 30 cars for the question cross-validation answers most often
in practice: which setting should the model have? The lower chart now has the degree from 1 to 12 on its x-axis. The
blue training error falls at every step, so it would always vote for the highest degree. In the **You** mode the six
ring cars are a _validation set_: for every degree the polynomial is fitted on the other 24 cars and scored on these six,
and the green curve shows the result. Pick the degree you trust with the slider. The scoreboard then reveals the true
error of your degree next to the degree that 5-fold cross-validation picks. In the **Algorithm** mode cross-validation
runs once for every degree: each step draws the K fold fits of that degree, the small dots are the errors of the single
folds and the orange line their mean. The lowest point of that line is the chosen degree.

<TryThis>

- In the **You** mode, pick the six test cars that lie closest to the curve. What does the test error say about the model? Then pick the six that lie furthest away.
- Press the random split button 15 times. How wide do the dots spread compared with the true error? Is the average of the dots better than a single dot?
- Set the degree to 8 and use the random split button again. Why do some splits give a huge error while others look fine?
- Move cars until only one test car is left. How reliable is that estimate?
- In the **Algorithm** mode, compare K = 2 with K = 30. Which has the larger spread between folds, which is closer to the true error, and what does each fit lose by training on fewer cars?
- Look at the standard deviation of the folds. If one fold is far above the others, what does it tell you about the data?
- In **Choosing the degree**, press the random split button twice. Which degree has the lowest green point now, and what is its true error? Keep pressing: how often does the lowest point move?
- Choose the degree by the training error alone. Where do you end up, and what does the scoreboard say?
- In the **Algorithm** mode, sweep with K = 5 and with K = 30. Do both pick the same degree? Why are the fold dots at degree 11 so far apart?

</TryThis>

---

## The estimate and its spread

Split the data into K folds and let MSE_k be the mean squared error on fold k of the
model fitted on all other folds. The cross-validation estimate is their mean:

<Formula tex={String.raw`\widehat{\mathrm{Err}}_{\mathrm{CV}} = \frac{1}{K}\sum_{k=1}^{K} \mathrm{MSE}_k`} />

Report it together with the spread of the folds, sd(MSE_1, …, MSE_K).
A single train/test split is the special case of using one fold only, which is why its estimate is so jumpy. Larger K
trains on more data and so is less pessimistic, but costs K fits and gives fold errors that are strongly correlated.

To choose a setting, such as the degree d, compute the CV estimate for every candidate and take the smallest:

<Formula tex={String.raw`d^{*} = \arg\min_{d}\ \widehat{\mathrm{Err}}_{\mathrm{CV}}(d)`} />

The model with degree d* is then fitted once more on all the data. A single validation split can do the same job, but
its curve is as jumpy as its estimate, so its lowest point jumps too. And the CV estimate of the winner is a little too
optimistic, because it won partly by luck: for an honest score, keep a test set that the choice never saw.

**Takeaway:** the training error is too optimistic, and one test set is a lottery. Cross-validation scores every car as a
test car exactly once and averages, so the estimate no longer depends on a lucky split. Always look at the spread of the
folds as well as at their mean. The same averaging makes choosing a setting stable: the training error always wants
more, one split picks by luck, the lowest point of the CV curve is a sound choice.
