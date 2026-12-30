<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A logistic regression is the model people trust because they can read it. Every feature gets one number, and it is
tempting to treat that list as a ranking of reasons: big coefficient, big influence. A **coefficient** is the change
in the log-odds of the outcome when that feature goes up by one unit, **all else equal**. Both halves of that sentence
can go wrong: "one unit" depends on how the column is measured, and "all else equal" breaks when features move together.

Here a bank has fitted a logistic regression on 240 past loan applications. It predicts repayment from income, debt
ratio, years in the job and the application number (a number the bank assigns, which cannot matter). In the **You**
mode you first answer a plain question: which feature matters most? Pick it from the raw coefficients. Then the three
switches unlock, and each one rewrites the model without changing what it predicts:

- **Income in € instead of k€.** The same income, a thousand times bigger numbers, so its coefficient is a thousand times
  smaller.
- **Per standard deviation.** Every coefficient is multiplied by the spread of its column, so it measures the change
  in log-odds for one typical step of that feature. Now the sizes are comparable.
- **A correlated twin.** Age joins years in the job. The two move together (correlation 0.79), and the model has to
  split one effect between two columns.

Beside the bars, the test accuracy and log loss show how little the model changes. The scoreboard compares your pick
with the feature that has the largest coefficient per standard deviation.

<Simulation />

Switch to **Algorithm**. It rewrites the model six ways in a row: k€, €, per standard deviation, back to k€, then with
age added, then raw again with age. The bars jump around while accuracy and log loss stay where they are. Below, a table
ranks the features three ways: by the raw coefficient, by the coefficient per standard deviation, and by **permutation
importance**, which shuffles one column of the test rows and measures how much the log loss rises. Only the last one
asks what the model actually loses.

What the numbers say. The raw coefficients are 0.092 for income (per k€), −0.062 for debt ratio, 0.066 for years in job
and −0.00018 for the application number: the noise column looks like the least important feature, simply because its
values run into the thousands. Per standard deviation they become 0.93, −0.67, 0.49 and −0.45, so income comes first, but
the application number is now almost as large as years in job, although it is noise. The permutation importance
ranks income (0.147) and debt ratio (0.089) far ahead, and puts years in job (−0.014) and the application number (0.006)
at zero, within their spread over the shufflings.

The twin does not do what the textbook says. You might expect the years-in-job coefficient to shrink; here it grows
from 0.066 to 0.079, and age, which has no effect of its own, gets −0.0096 per year. The effect is not halved but
redistributed along a direction the data cannot pin down: the loss surface over the two coefficients is a long, narrow
valley, and the fit sits somewhere in it. Test accuracy moves from 75.8 % to 77.5 % (two rows of 120) and log loss
from 0.5345 to 0.5382, which is noise. A model whose coefficients change by a fifth because of a column that adds
nothing is not telling you the effect of years in the job.

<TryThis>

- Before touching a switch, pick the feature you think matters most. Then flip **Income in** to €. Does your pick still look right, and what does the scoreboard say?
- Switch to **per standard deviation**. Which feature leads, and which comes last? The application number is noise: what does its bar tell you?
- Compare the test accuracy and log loss before and after the unit change. What did the switch change about the model?
- Add the correlated twin with raw coefficients. What happens to the years-in-job coefficient and to the age coefficient, and what does the accuracy do? Then look at the valley: why can the data not decide between the points along it?
- In **Algorithm** mode, find the application number in the table. Where does it rank by raw coefficient, per standard deviation and permutation importance? Which ranking would you give to a loan officer?
- The permutation importance of years in the job is slightly negative. What does that say about how much the model needs this feature on new rows, and why can the coefficient still be large?

</TryThis>

---

## The formulas

A logistic regression is linear in the log-odds. The probability of repayment is its sigmoid:

<Formula tex={String.raw`\log\frac{p}{1-p} = b + \sum_j w_j\,x_j, \qquad w_j^{\text{std}} = w_j \cdot \operatorname{sd}(x_j)`} />

The coefficient w<sub>j</sub> is the change in log-odds per unit of x<sub>j</sub>, e<sup>w<sub>j</sub></sup> is the factor on the odds. Measuring x<sub>j</sub> in
units a thousand times smaller multiplies sd(x<sub>j</sub>) by a thousand and divides w<sub>j</sub> by a thousand, so the product
w<sub>j</sub><sup>std</sup> does not change. That is why the standardised coefficient is comparable across features and the raw one is not.

Standardising fixes the units, not the second problem. With strongly correlated columns the loss is nearly flat along a
direction in which one coefficient rises while the other falls, and the fitted values there are decided by small
accidents of the sample. Neither the raw nor the standardised coefficient can then be read alone. For importance
use a measure that asks the model what it loses on new data, such as permutation importance, or one that splits a
single prediction fairly among the features, such as Shapley values.

**Takeaway:** a coefficient is "change in log-odds per unit, all else equal". Units make raw coefficients incomparable,
standardising makes them comparable, and correlated features make "all else equal" meaningless: the fit can shift the
effect between them at almost no cost. Do not read a coefficient list as a ranking of reasons. Standardise it at the
least, and ask a permutation or Shapley measure what the model uses.
