<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A bank approves a loan when the model's probability of repayment reaches a **threshold**. The applicants belong to two
groups, A and B. The model never sees the group, only income, debt ratio, years in the job, age, district and the
application number. Is the decision fair? That depends on what you compare. Three common definitions look at the two
groups side by side, each at a different point of the confusion matrix:

- **Demographic parity**: the same share of each group is approved (equal approval rates).
- **Equal opportunity**: of the applicants who would repay, the same share is approved (equal true positive rates).
- **Predictive parity**: of the approved applicants, the same share repays (equal precision).

The base rates differ. In the 120 test applications 76 % of group A repay, but only 52 % of group B, because group B
earns less on average. When the base rates differ, these definitions cannot all hold at once. Even a perfect model would
approve each group at its own base rate, and equal precision and equal error rates only go together for a perfect model. The simulation lets you see why.

In the **You** mode, set one threshold for everyone or one per group. For each of the three definitions the table shows
the gap between the groups (B minus A) on a small gauge, and a check mark when it is within 5 percentage points (pp).
In the strips above it, every dot is a test application at its predicted probability, repaid ones above the line and
defaulted ones below. Moving a threshold moves dots from one side of the decision to the other, and what fixes one gap
usually opens another.

<Simulation />

Switch to **Algorithm**. For each definition in turn it searches every pair of thresholds for the most accurate one whose
gap for that definition is within 5 pp. The table lists the results next to your thresholds, so you see what
each one does to the other two gaps and to accuracy. A fourth row searches for the pair with the smallest largest gap over all three criteria, among pairs with an accuracy of at least 70 %. It is a single threshold of 0.43 for both groups: the largest gap is still 13.3 pp, at 72.5 % accuracy. The scoreboard compares the largest of your three gaps with it. Closing one gap by the book (the first three results have a largest gap of 19.4 pp or more) is not the same as keeping all three small, and within a reasonable accuracy none of them gets below about 13 pp.

<TryThis>

- At one threshold of 0.50 the TPR gap is already within 5 pp (3.3 pp), but approval rate and precision are about 15 pp apart. Which definition would you call fair here?
- Switch to one threshold per group and close the approval-rate gap by hand. The algorithm finds 0.58 for group A and 0.45 for group B (gap 4.2 pp). What happens to the precision gap, which grows to 19.4 pp, and why does a lower bar for B make its precision worse?
- Try to get all three gauges green at once. No pair of thresholds manages it. With accuracy of at least 70 % the smallest largest gap is 13.3 pp (the fourth row); without the accuracy floor, 10.5 pp needs thresholds of 0.95 and 0.94, an accuracy of 40.8 %, and approving hardly anybody. Why, with base rates of 76 % and 52 %?
- In Algorithm mode, pick the equal-opportunity row. The thresholds are 0.36 and 0.44 and the TPR gap is 4.4 pp. How large are the approval-rate gap (20.8 pp) and the precision gap (12.7 pp) now?
- Pick the precision row. The thresholds 0.20 and 0.67 make the precision gap 4.3 pp, but group A is approved at 96 % and group B at 48 %. Why does equal precision force such different approval rates?
- In the proxy section, switch to the model without district. By how many points does the approval gap shrink, and why not to zero?

</TryThis>

---

## The group is not in the data, but it is in the features

Dropping the sensitive column is called "fairness through unawareness". Other columns can stand in for the group: a
**proxy**. Here the groups live in different districts: 11 % of the applications from district 1 are group B, but 81 %
of those from district 4. Refitting the model without district, at a threshold of 0.5, narrows the approval gap from
15.3 pp to 8.3 pp. That helps, but it does not close the gap. Group B also earns less (35 k€ on average against 42 k€),
and income really does drive repayment, so the model keeps using it. (Accuracy on the test applications rises from
72.5 % to 75.8 %, but with 120 test rows one application is 0.8 pp, so that is within the noise.) Removing a feature
changes how the model reaches its decisions, but it does not by itself make the outcome equal.

---

## Which definition is right?

None of them follows from the data. Which gap to close is a decision about what a wrong decision costs whom: a wrongly
rejected applicant who would have repaid, or a loan that is granted and defaults. Equal opportunity protects the first,
predictive parity the second, demographic parity looks at the outcome only. Kleinberg et al. and Chouldechova showed
that, with different base rates, no model short of a perfect one can satisfy equal error rates and equal precision at once. The choice between
them cannot be made by a calculation.

<Formula tex={String.raw`P(\hat{Y}=1 \mid A) = P(\hat{Y}=1 \mid B)`} />

<Formula tex={String.raw`P(\hat{Y}=1 \mid Y=1, A) = P(\hat{Y}=1 \mid Y=1, B)`} />

<Formula tex={String.raw`P(Y=1 \mid \hat{Y}=1, A) = P(Y=1 \mid \hat{Y}=1, B)`} />

The first line is demographic parity, the second equal opportunity (equal true positive rates), the third predictive
parity (equal precision). A threshold per group is a post-processing step, it changes decisions but not the model.

**Takeaway:** fairness metrics compare the groups' confusion matrices, and each definition looks at a different
rate. With different base rates they pull against each other, so closing one gap opens another. Leaving out the
sensitive column helps only partly when proxies such as district and income carry it. Which gap to close is a decision for people,
made with the costs of each kind of mistake in view.
