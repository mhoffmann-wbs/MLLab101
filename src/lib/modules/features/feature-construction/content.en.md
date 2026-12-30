<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A bank does not lend money because your income is high or because your costs are low. It lends money when there is
enough left at the end of the month: **income − costs**. The data holds income and costs as two separate columns,
and the model only sees what is in the columns. If the answer lives _between_ two columns, you can hand it to the
model as a new column. That is feature construction: domain knowledge turned into arithmetic.

Whether it helps depends on the model as much as on the column. In the **You** mode you build columns from two raw
columns with +, −, · or /. The model refits at once on the 80 training rows and is scored on the 40 test rows. The big
chart shows the two main raw columns, and its background is what the model predicts at each point. A split on
income − costs is a vertical line in the column income − costs, but here in the raw plane it shows up as a
**diagonal**. The chart below plots the target against your newest column.

<Simulation />

Four examples show four situations:

- **Loans**: the rule is a difference. The tree has to build the diagonal out of horizontal and vertical steps; with
  income − costs one split does it. Logistic regression already draws a straight boundary at any angle, so the
  difference gives it nothing new.
- **Courier**: the minutes are distance / speed, plus a few minutes per stop. This is a curve in the raw columns, and
  no weighted sum of distance and speed gets close. With the ratio the linear model drops to the noise level.
- **Carpets**: the price follows the area, length · width. The iso-lines of the price are hyperbolas, and a linear
  model on the raw columns can only draw parallel straight lines.
- **Hotel**: the bill counts nights, check-out − check-in. Two dates that are each meaningless on their own and
  strongly correlated: the tree on the raw columns is lost, the linear model again gets the difference for free.

In **Algorithm** mode the computer does what you did, only exhaustively: for every pair of columns it builds the
sum, the difference, the product and both ratios, adds each one to the raw columns in turn and scores it by 5-fold
cross-validation on the training rows. The test rows play no part in the choice. The bars show the CV score of each
candidate, the rings the test score it would have reached. Watch out for candidates built from a noise column
(age, pile height): with 15 tries, some of them look a little better than the raw columns by luck alone.

<TryThis>

- **Loans**, decision tree with depth 2: build income − costs. How do the regions change, and how many leaves does the tree need now? Then raise the depth on the raw columns alone. How deep does the tree have to go to come close?
- Switch the loans to **logistic regression** and build income − costs again. Why does the test accuracy not move? Try costs / income too.
- **Courier**, linear regression: try distance − speed, distance · speed and distance / speed. Which one brings the RMSE down to about the noise of 1.5 minutes? Switch on the true rule and compare the iso-lines.
- **Carpets**: build length · width and then drop the raw columns. Does the model still need them?
- **Hotel**, decision tree: compare the raw columns with check-out − check-in at depth 1, 2 and 4. Then switch to linear regression. What does the equation do with the two dates?
- In **Algorithm** mode, look for a candidate with a noise column whose bar beats the raw columns. Does its ring (test score) agree?

</TryThis>

---

## The formulas

A tree splits one column at a time, so its boundaries are axis-parallel. A split on the built column is a slanted line
in the raw columns:

<Formula tex={String.raw`\text{income} - \text{costs} \le c \quad\Longleftrightarrow\quad \text{costs} \ge \text{income} - c`} />

For a linear model, sums and differences add nothing, because the weights can absorb them:

<Formula tex={String.raw`w_1\,A + w_2\,B + w_3\,(A - B) = (w_1 + w_3)\,A + (w_2 - w_3)\,B`} />

Products and ratios are different. They cannot be written as a weighted sum of A and B, so a linear model needs them
as columns:

<Formula tex={String.raw`\text{minutes} \approx b + \beta_1\,\frac{\text{distance}}{\text{speed}} + \beta_2\,\text{stops}`} />

A ratio is only safe when the denominator cannot be zero, so build it from columns that are always positive.

**Takeaway:** a good new column puts the answer where the model can reach it. A tree needs combinations of columns
spelled out, while a linear model needs only the non-linear ones (products, ratios). Domain knowledge tells you which
combinations make sense; a search over all of them finds some by chance too, so judge them on data that played no
part in the choice.
