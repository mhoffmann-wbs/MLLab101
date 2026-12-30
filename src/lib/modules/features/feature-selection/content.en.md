<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

More columns always look better on the data you fit. A linear model with one more column can only lower its training
error, even if the column is noise, because the extra weight lets it bend towards whatever the rows happen to contain.
So the training error cannot tell you which columns to keep. You need to score the model on rows it has not seen.

That is what **cross-validation** does. It splits the training rows into five folds, fits on four, scores on the fifth
and averages. A column that carries a real signal lowers this number. A column that only lets the model memorise
noise does not.

The data are 50 flat listings with rent as the target and nine candidate columns: living area, distance to the
centre, building age, balcony, floor, number of rooms, photos in the listing, length of the street name and the day of
the month the flat was listed. The first 30 listings are the training set. The last 20 are a **locked test set**: you
look at them once, when you are done choosing.

In the **You** mode you switch columns on and off. Every subset you try becomes a point in the chart: a diamond for its
training RMSE, a dot for its cross-validated RMSE. The scoreboard compares the CV RMSE of your current subset with the
best the algorithm finds. Then unlock the test set to see how your choice and the algorithm's choice do on listings
neither has touched. You can lock it again and keep trying, but notice what that does to the test set.

<Simulation />

In the **Algorithm** mode, **greedy forward selection** starts with no columns. In every step it tries each remaining
column, scores the model with that column added by 5-fold cross-validation and keeps the best one. Press play and watch
the bars: they show the CV RMSE of every candidate in the step, and the chosen one is highlighted. The chart tracks
the two errors after each step. The training error (dashed) falls with every column, while the CV error falls, reaches
a minimum and rises again once noise columns join. The light dots are the CV RMSE of all 512 possible subsets, so you
can see how close greedy search gets to the best one. The algorithm picks the step with the lowest CV RMSE.

Some columns deserve a closer look. The number of rooms follows the living area closely, so it adds little once the
area is in. And photos, street-name length and listing day have nothing to do with the rent, yet the training error
likes them anyway.

<TryThis>

- Start with all nine columns on. Then switch columns off one at a time. Which removals lower the CV RMSE, and what happens to the training RMSE?
- Build the subset that you think is right (size, distance, age, balcony, floor). How close is its CV RMSE to the algorithm's best? Add one of the three noise columns and compare both errors.
- Try rooms instead of size, and then both together. Why does the second column add so little?
- In Algorithm mode, step through slowly. At which step does the CV RMSE stop falling, and which columns did the algorithm add after that?
- Unlock the test set for a subset with many columns and for the algorithm's pick. Which of the two training RMSEs would have told you the truth?

</TryThis>

---

## The formulas

The cross-validation error is the mean of the K fold errors, each computed on rows that the fit did not see:

<Formula tex={String.raw`\mathrm{CV}(S) = \frac{1}{K}\sum_{k=1}^{K} \mathrm{MSE}_k(S)`} />

The tables show its root, in euros:

<Formula tex={String.raw`\mathrm{RMSE}_{\mathrm{CV}}(S) = \sqrt{\mathrm{CV}(S)}`} />

In every step of forward selection, the column that gives the lowest CV error is added to the set S:

<Formula tex={String.raw`j^{*} = \underset{j \notin S}{\arg\min}\ \mathrm{CV}\bigl(S \cup \{j\}\bigr), \qquad S \leftarrow S \cup \{j^{*}\}`} />

With p columns there are 2^p subsets. Forward selection fits only about p(p+1)/2 models of them (45 here, instead of 512), so it can miss the best subset.

**Takeaway:** training error only ever falls when you add columns, so it cannot choose them. Choose by cross-validation on the training rows, add columns one at a time if you cannot try all subsets, and look at the test set once, at the end. Every choice you make by looking at a score uses that score up a little.
