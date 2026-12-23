<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Some numbers of a model are learned from the data, like the slope of a line. Others you set **before** fitting, and
the data cannot tell you directly what they should be. These are the **hyperparameters**: the depth of a tree, the _k_
in k-nearest neighbours, or, for the support vector machine below, **C** and **γ**.

Here, an RBF support vector machine has to separate two interleaving half moons. **C** says how hard a mistake on a
training point is punished. **γ** says how local each training point's influence is: with a small γ it reaches far and
the boundary is smooth, with a large γ it reaches only a short way and the boundary wraps around single points.

Every hyperparameter has to be judged by **cross-validation** on the training data, never on the test set. The grid
below has 4 values of C and 5 values of γ, so 20 cells. Each cell is scored by the mean accuracy over 5 stratified folds
of the 80 training points.

In the **You** mode every cell is hidden. You have five picks: open a cell to see its cross-validated accuracy, and
the plot shows the decision region of that machine, fitted on all training points. Can you find the best cell before the
grid search does?

<Simulation />

Switch to **Algorithm** and press the button. The **grid search** (scikit-learn's `GridSearchCV`) opens every cell in
order, C row by row and γ from left to right, and marks the cell with the highest mean accuracy.

Then comes the step that makes the search honest. The best cell is refitted on all the training data and scored on the
**test set**, 100 points that were never used to choose anything. That score is usually a bit lower than the best CV
score: among 20 cells you picked the one that looked best, and some of that is luck.

<TryThis>

- In the **You** mode, find the best cell within your five picks. Which cells did you rule out first, and why?
- Open a cell with the largest γ (10). Look at the region and compare the training accuracy with the CV accuracy. What does a huge γ do, and why is this overfitting?
- Open a cell with the smallest γ (0.1) and a small C. The region is almost a straight band. Why is this underfitting?
- Let the algorithm fill the grid, then turn the test points on. Why is the test score a bit lower than the best CV score?
- A grid grows fast: 5 hyperparameters with 10 values each is 100,000 cells, each needing 5 fits. How could trying random cells, as `RandomizedSearchCV` does, still find a good one?

</TryThis>

## The kernel and the score

The RBF kernel measures how similar two points are. γ sets how quickly similarity falls with distance:

<Formula tex={String.raw`K(x, x') = \exp\!\bigl(-\gamma\,\lVert x - x'\rVert^2\bigr)`} />

The search picks the hyperparameters that maximise the mean score over the k folds. Here, the score is accuracy and
k = 5, and the model is fitted on the training data without fold j and scored on fold j:

<Formula tex={String.raw`(C^\ast, \gamma^\ast) = \arg\max_{C,\,\gamma}\; \frac{1}{k}\sum_{j=1}^{k} \text{accuracy}\bigl(f_{C,\gamma}^{(-j)},\ \text{fold } j\bigr)`} />

Only after this choice is made does the test set get used, once, to report how good the chosen model is.

**Takeaway:** hyperparameters are chosen with cross-validation, never with the test set. A grid search tries every
combination, a random search tries a sample of them, and either way the test score is the last and honest step.
