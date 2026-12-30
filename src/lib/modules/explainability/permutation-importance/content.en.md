<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A bank has a model that predicts whether a loan will be repaid. It looks at six things about each application: income,
debt ratio, years in the job, age, district and the application number. Which of them does the model actually rely on?

One way to find out needs nothing but the model's predictions. Take the test applications and **shuffle one column**:
every applicant keeps their other values but gets the income (say) of a random other applicant. The values of that
column are all still there, only their link to the outcome is broken. If the model relied on income, its accuracy now
falls. If it ignored income, nothing happens. The drop in accuracy is that feature's **permutation importance**.

In the **You** mode, first rank the six features by how much you think the model relies on them. Then press **Shuffle**
next to a feature. Each press draws a new random shuffle of that column and shows the accuracy on the test rows with
this column shuffled, next to the baseline. The small table shows the first six test rows before and after, so you can
see which values moved and which decisions flipped. The scoreboard compares your ranking with the algorithm's.

<Simulation />

Switch to **Algorithm**. It shuffles every column ten times, each time with the same ten shuffles, and shows the mean
drop as a bar, with the spread of the ten repeats as dots and a whisker. Below it is the model's **built-in impurity
importance**: how much each feature's splits improved the trees during training.

The two charts disagree, and the disagreement is the point. The application number is a number the bank assigns, pure
noise. The model still splits on it, because with 240 training rows it can find splits that happen to fit, and so the
built-in importance gives it 0.170, third place, just ahead of years in the job (0.167). On the test rows,
shuffling it changes the accuracy by less than one point, in either direction. The model memorised noise in training and
the test rows show that this noise does not help.

The switch **Computed on** shows the other half of the lesson. On the **training rows** the application number gets
a permutation importance of 7 points, more than age or district. The model's accuracy there is 90 %, against 72.5 % on
the test rows, and shuffling the number destroys exactly the memorised part. Permutation importance on data the model
has seen credits whatever it memorised, so compute it on held-out data.

Two limits are worth knowing. The test set has only 120 rows, so the numbers move with the shuffle: the whiskers show by
how much, and a drop smaller than the whisker is not a drop. And **correlated features share their importance**.
Age and years in the job move together (age is 0.79 correlated with years in the job), so when you shuffle one the
model can lean on the other. Both can look less important than they really are, and a feature with a true effect can
come out near zero because a twin covers for it.

---

## Drop the column instead

Switch **Example** to **Drop & refit**. Instead of shuffling a column of the one fitted model, you now **train the
model again without that column** and score the refit on the same test rows. The difference to the full model is the
feature's **drop-column importance**. Both charts in this example are scored by **log loss**, not accuracy: a refit
moves many borderline probabilities a little, and accuracy only counts the ones that cross 0.5, so on 120 rows it jumps
by whole decisions. Log loss reacts to every probability.

The two methods answer different questions. Permutation importance asks how much **this fitted model uses** a column.
Drop-column importance asks how much **the model needs** it: whether a model trained without it can do just as well.
Income (0.109) and debt ratio (0.071) are needed either way. For the rest the answers part:

- Years in the job get a permutation importance of 0.060 but a drop-column importance of only 0.006, age 0.027 against
  0.002. The fitted model leans on them, yet a model trained without one of them uses the other, or the remaining
  columns, and loses almost nothing. Even dropping both together does not hurt here (−0.005): with 240 training rows
  the small true effect of years in the job is not worth its noise.
- The application number gets 0.026 from shuffling, because the model's predictions depend on it and scrambling it adds
  noise. Dropped, it comes out **negative** (−0.011): the model is better without it. Drop-column importance shows the
  memorised noise most directly.

Drop-column importance has a price: one full refit per feature, seven boosted models here instead of one. With many
features or a slow model that adds up, which is why permutation importance is the everyday tool.

<TryThis>

- Before you shuffle anything, rank the six features. Then shuffle each one a few times. Does one shuffle tell you enough, or do the results jump around?
- Shuffle income several times and look at the table. Which rows change their decision, and what do they have in common?
- Shuffle district and the application number. Is the accuracy ever _higher_ than the baseline? What does a negative drop mean?
- Switch to Algorithm. Which feature comes first in the permutation chart and which in the built-in chart? Where does the application number land in each?
- Switch **Computed on** to training rows. Which bars grow most, and what does that say about what the model memorised?
- Age has no effect of its own in this data, only years in the job does. Why does age still get a small permutation importance?
- Look at the whiskers on the test rows: which neighbours in the ranking are too close to call?
- Switch to **Drop & refit** and rank the features again, this time by how much the model _needs_ them. Then drop each one. Which feature costs less than you expected?
- Compare the two charts in Algorithm mode. Which features does the fitted model use more than it needs?
- Why can the application number come out negative when it is dropped, but positive when it is shuffled?

</TryThis>

---

## The formula

Let _s_ be the model's score (here accuracy) on the data, and _s<sub>k,j</sub>_ the score after shuffling column _j_ in
repeat _k_, out of _K_ repeats:

<Formula tex={String.raw`\text{importance}_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}`} />

Drop-column importance replaces the shuffled score by the score _s<sub>−j</sub>_ of a model trained again without column
_j_ (with log loss as the score, the sign is flipped so that a larger loss means a larger importance):

<Formula tex={String.raw`\text{importance}_j^{\text{drop}} = s - s_{-j}`} />

---

## Takeaway

Permutation importance asks the model a fair question: how much worse are you without this column's information? It needs
no access to the model's insides, works for any score, and when computed on held-out data it does not reward
memorised noise the way the built-in importance can. Read it with its spread, and remember that correlated features
share the credit. When you want to know whether the model could do without a feature, drop it and
refit: that costs one training per feature, but it tells uses and needs apart.
