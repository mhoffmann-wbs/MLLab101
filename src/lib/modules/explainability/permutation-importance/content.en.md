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

<TryThis>

- Before you shuffle anything, rank the six features. Then shuffle each one a few times. Does one shuffle tell you enough, or do the results jump around?
- Shuffle income several times and look at the table. Which rows change their decision, and what do they have in common?
- Shuffle district and the application number. Is the accuracy ever _higher_ than the baseline? What does a negative drop mean?
- Switch to Algorithm. Which feature comes first in the permutation chart and which in the built-in chart? Where does the application number land in each?
- Switch **Computed on** to training rows. Which bars grow most, and what does that say about what the model memorised?
- Age has no effect of its own in this data, only years in the job does. Why does age still get a small permutation importance?
- Look at the whiskers on the test rows: which neighbours in the ranking are too close to call?

</TryThis>

## The formula

Let _s_ be the model's score (here accuracy) on the data, and _s<sub>k,j</sub>_ the score after shuffling column _j_ in
repeat _k_, out of _K_ repeats:

<Formula tex={String.raw`\text{importance}_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}`} />

## Takeaway

Permutation importance asks the model a fair question: how much worse are you without this column's information? It needs
no access to the model's insides, works for any score, and when computed on held-out data it does not reward
memorised noise the way the built-in importance can. Read it with its spread, and remember that correlated features
share the credit.
