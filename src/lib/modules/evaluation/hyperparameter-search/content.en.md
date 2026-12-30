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

The second example, **Random search**, keeps the budget of 20 machines but lets them land anywhere in the box that
the grid covers. Here you move a cross to any C and γ and try it.

<Simulation />

Switch to **Algorithm** and press the button. The **grid search** (scikit-learn's `GridSearchCV`) opens every cell in
order, C row by row and γ from left to right, and marks the cell with the highest mean accuracy.

Then comes the step that makes the search honest. The best cell is refitted on all the training data and scored on the
**test set**, 100 points that were never used to choose anything. That score is usually a bit lower than the best CV
score: among 20 cells you picked the one that looked best, and some of that is luck.

---

## Random search with the same budget

The grid tests 20 machines but only **5 values of γ** and 4 values of C. If one hyperparameter matters much more than
the other, as γ does here, 15 of the 20 fits only repeat γ values that were already tested. A **random search**
(`RandomizedSearchCV`) draws C and γ independently, uniformly on a log scale. With the same 20 fits it tests 20
different values of γ _and_ 20 different values of C.

In the example **Random search**, Algorithm mode draws 20 points and compares the best one with the grid. The lower
chart puts every machine on the γ axis: the grid's machines stack in five columns, the random draws spread out. At the
end the map is shaded with the CV accuracy over the whole box. On these moons the area of good machines is wide and
flat, so both searches usually end at 0.938. Some draws reach 0.95 or stop at 0.925. On the test set every winner lands
between 0.85 and 0.89. A difference of one training point in CV says little about the test score.

Random search pays off when there are many hyperparameters. A grid with 10 values for each of 5 hyperparameters needs
100,000 cells, but the chance that a random draw is good does not depend on how many hyperparameters there are. It
depends only on the share of the space that is good.

<TryThis>

- In the **You** mode, find the best cell within your five picks. Which cells did you rule out first, and why?
- Open a cell with the largest γ (10). Look at the region and compare the training accuracy with the CV accuracy. What does a huge γ do, and why is this overfitting?
- Open a cell with the smallest γ (0.1) and a small C. The region is almost a straight band. Why is this underfitting?
- Let the algorithm fill the grid, then turn the test points on. Why is the test score a bit lower than the best CV score?
- In the example **Random search**, let the algorithm draw and count the columns in the lower chart. How many values of γ did the grid test, and how many did the random search test, with the same number of fits?
- Press **New draw** a few times. How often does the random search beat the grid in CV, and does it beat it on the test set as well?
- Use your five tries in the **You** mode of the random example. Where did you look first, and does the shaded map at the end agree with you?

</TryThis>

---

## The kernel and the score

The RBF kernel measures how similar two points are. γ sets how quickly similarity falls with distance:

<Formula tex={String.raw`K(x, x') = \exp\!\bigl(-\gamma\,\lVert x - x'\rVert^2\bigr)`} />

The search picks the hyperparameters that maximise the mean score over the k folds. Here, the score is accuracy and
k = 5, and the model is fitted on the training data without fold j and scored on fold j:

<Formula tex={String.raw`(C^\ast, \gamma^\ast) = \arg\max_{C,\,\gamma}\; \frac{1}{k}\sum_{j=1}^{k} \text{accuracy}\bigl(f_{C,\gamma}^{(-j)},\ \text{fold } j\bigr)`} />

Only after this choice is made does the test set get used, once, to report how good the chosen model is.

If a share q of the search space is good, n independent random draws miss it every time with probability (1 − q)ⁿ. So
at least one of them is good with probability

<Formula tex={String.raw`P(\text{at least one good draw}) = 1 - (1 - q)^n`} />

Here about 16 % of the box reaches a CV accuracy of 0.925, so 20 draws find such a machine with a probability of 97 %.
For the top 5 % of any space, 60 draws are enough for 95 %, however many hyperparameters there are.

**Takeaway:** hyperparameters are chosen with cross-validation, never with the test set. A grid search tries every
combination, a random search tries a sample of them, and either way the test score is the last and honest step.
