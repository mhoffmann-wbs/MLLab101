<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A boosted model with a hundred trees is a black box: you can ask it for a prediction, but not how the prediction depends
on one feature. **Partial dependence** answers that question by brute force. Pick a feature, say income. Take one
applicant, keep everything about them as it is, set only the income to a value on a grid, and ask the model. Repeat for
every grid value and you get one curve for that applicant: an **ICE line** (individual conditional expectation). Do it for
all 240 training applicants and average the lines: that average is the **partial dependence (PD) curve**.

The grid is the one scikit-learn uses: 20 evenly spaced values between the 5th and the 95th percentile of the feature.
The ticks along the bottom (the _rug_) show where the training rows really lie.

In the **You** mode, sketch the curve before you see anything. Drag the six handles to say how likely repayment is, on
average, at each value of the feature. The scoreboard gives the root mean squared distance (RMSD) between your sketch
and the PD curve; the switch reveals the curve itself.

<Simulation />

Then switch to **Algorithm** and press the button. It first shows five single applicants, each with a line of their own
and a dot where they really are, then all 240 lines, then their average in orange.

---

## Centred lines

In the debt-ratio chart the 240 lines start at very different heights, from P = 0.07 to 0.98, so it is hard to see
which of them fall far and which hardly move. Switch **Example** to **Centred lines**: every line is shifted so that it
starts at 0 at the left end of the grid. This is the **centred ICE plot** (c-ICE). Each line now shows only how much that
applicant's P(repaid) changes, and the orange average is the PD curve shifted the same way.

The lines are coloured by income. For debt ratio they end between −0.80 and −0.01, the middle half between −0.49 and
−0.20. Applicants earning under 30 k€ lose 0.44 on average, those earning 45 k€ or more only 0.22. The average of −0.35
describes almost nobody: the fan of lines is the honest picture. Part of the gap is the probability scale (a high
earner starting near 0.95 has less room to fall per step in log-odds), part is what the trees learned.

<TryThis>

- Sketch **income** first, then reveal the PD curve. Where does it rise fastest, and where is it flat? A tree model can only draw steps, so what happens to a smooth sketch?
- Build the **income** curve and look at the 240 thin lines. Do they all rise? How different are their heights and slopes?
- Switch to **debt ratio**. The true effect only starts at about 25 %. Sketch it before you look, then build the curve: does the PD curve agree with you below 25 %? Why are only about half of the lines flat there?
- In the same chart, compare an applicant with high income and one with low income. Why does the same rise in debt ratio cost one of them more?
- Switch to **years in job** and look at the dashed parts. Why would a 21-year-old have a line at 20 years in the job? Which share of all ICE points is impossible?
- Compare the **years in job** curve with the **income** one: which of the two would you trust more, and why?
- Switch to **Centred lines** and sketch the centred debt-ratio curve: how far does P(repaid) fall on average between 9 % and 44 %? Then build it and compare the violet and the blue lines.
- In the centred income chart, which applicants gain the most from a higher income? Does the average describe a typical line?

</TryThis>

---

## What the curves can and cannot say

PD at a grid value v is the average prediction when every applicant is given the value v:

<Formula tex={String.raw`\text{PD}_j(v) = \frac{1}{n}\sum_{i=1}^{n} f\bigl(x_i \text{ with } x_{ij} := v\bigr)`} />

Here f is the model's P(repaid), x<sub>i</sub> is applicant i, and x<sub>ij</sub> is their feature j. One ICE line is a
single term of that sum, plotted over v.
A centred ICE line subtracts the line's own value at the first grid point v<sub>1</sub>:

<Formula tex={String.raw`\text{cICE}_i(v) = f\bigl(x_i \text{ with } x_{ij} := v\bigr) - f\bigl(x_i \text{ with } x_{ij} := v_1\bigr)`} />

**The average can hide the lines.** A flat PD curve may be made of lines that go up and lines that go down. The debt
ratio shows a milder version: below 25 % the average is almost flat, yet many individual lines wiggle, and above 25 % the
lines fall by very different amounts, because applicants differ in income. When the lines do not run parallel, the
feature's effect depends on the other features, and the average alone does not show it. That can be an interaction
the trees learned, or simply the probability scale: an applicant who is already near 0.95 has little room left to
rise, one near 0.5 has a lot. The same change in log-odds moves their probabilities by different amounts.

**PD uses applicants who cannot exist.** Setting years in job to 20 for a 21-year-old combines values that never occur
together, and the model has never seen anything like it. PD averages over those made-up rows as if they were real. This
happens whenever features are correlated; for years in job and age it is built into the data. A common fix is the **ALE
plot** (accumulated local effects), which only compares applicants with neighbouring values of the feature, so it stays
in regions with data.

**Takeaway:** an ICE line shows what the model does to one applicant when one feature moves, and the PD curve is their
average. Look at the lines before you trust the average, and be careful where the feature is tied to others.
