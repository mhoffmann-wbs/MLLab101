<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

The loan model from this chapter gives one applicant a probability of repayment, say 0.988. Averaged over the training
applicants, the model predicts 0.671: the **base value**. The model's answer is therefore 0.318 above average. Which of the six
features is responsible, and how much does each deserve of that 0.318?

There is a natural way to find out: start from the average applicant and **add the features one by one**. At first
nothing is known about the applicant, so the prediction is the base value. Add the income and the prediction moves;
add the debt ratio and it moves again. Every change is booked to the feature you just added. After the sixth feature
you are at the model's prediction, and the six changes add up to exactly the difference.

There is a catch: **the order matters**. If income goes first, it gets the credit for everything income can do on its
own. If it goes last, the other features have already moved the prediction, and income only gets what is left, which
can be more or less, because a model can combine features. A fair share has to take every order into account: the
**Shapley value** of a feature is its average contribution over all orders (with six features, 6! = 720 of them).

One step needs a word. "Adding a feature" means: fix it to the applicant's value and let the features that have not
been added yet take the values of the background rows (here the 240 training applicants), then average the model's
predictions over those rows. This is the **interventional** way. The alternative, "only look at applicants like this
one", would let a feature that is merely correlated with the added one share its credit.

In the **You** mode pick an applicant and click the features in the order you like. Each click adds a bar to the
waterfall, from the base value towards the prediction. Finish a few orders (or press the random button) and the table
shows the average of your orders. The scoreboard measures how far it is from the exact Shapley values; every further
order brings you closer.

<Simulation />

Switch to **Algorithm**. The exact Shapley values are shown as a waterfall sorted by size, with the base value and the
prediction marked. The button averages over all 720 orders in a shuffled sequence and lets you watch the average settle
on the exact values. There are only 2<sup>6</sup> = 64 different sets of fixed features, so every order is a cheap
lookup. For 20 features it would be a million sets, which is why libraries approximate.

<TryThis>

- Take **Clearly approved**. Click income first, then in any order. Then click income last. Income gets +0.217 in the first order and +0.028 in the second. Why does the same feature earn so differently? Compare both with its Shapley value of +0.124.
- For **Clearly rejected**, income is worth −0.313 if added first and −0.479 if added last. Does it ever change its sign? Check the Algorithm mode for the final word.
- Press **Random order** once, then again and again. How many orders do you need before the distance on the scoreboard drops below 0.05 for the **Close call**? Does the average always get closer with every order?
- Pick **Number counts**. The application number is noise, yet it takes −0.279, more than the debt ratio. The model has memorised something about the training data. Would a good model give it 0?
- Pick **Close call**. Years in job gets −0.278 and age only −0.029, although the two are almost the same information (age and years in job move together). Click age before years in the job, then after it. What does the order do to the two?
- Watch the Algorithm animation for the first few orders. After how many orders do the bars stop jumping visibly?
- Look at the sum row of the table in every mode. What is it always equal to, for every order and for every applicant?

</TryThis>

---

## What fair means

Four properties single out the Shapley value as the only way of sharing the difference that is fair in this sense:

- **Efficiency:** the values add up to the difference between the prediction and the base value. No credit is lost or invented, whatever the order.
- **Symmetry:** two features that add exactly the same to every set of other features get the same value.
- **Dummy:** a feature that never changes the prediction, whichever features are already in, gets 0.
- **Additivity:** for a model that is the sum of two models, the values are the sums of the two sets of values.

---

## The formula

Write N for the set of all p features and v(S) for the value of a set S of fixed features: the mean prediction over the background with the features in S set to the applicant's values, so v(∅) is the base value and v(N) is the prediction.

<Formula tex={String.raw`\varphi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!\,(p-|S|-1)!}{p!}\,\bigl(v(S \cup \{j\}) - v(S)\bigr), \qquad v(S) = \frac{1}{n}\sum_{i=1}^{n} f\bigl(x_S,\, b_{i,\text{rest}}\bigr)`} />

The weight is the share of orders in which exactly the features in S come before j, so this is the same average over
all orders, written as a sum over the 64 sets. The Python panel computes it both ways and checks that they agree. The
[SHAP](https://shap.readthedocs.io) library (`shap.Explainer`) does this for you and approximates it for large models;
for this tiny case, the commented-out lines in the snippet give the same numbers. It does not run in the browser.

A caution: the values give credit for the **model's output**, not for what happens in the world. A high value for
income says that the model relies on income here, not that raising this applicant's income would cause the repayment.
And a feature like the application number can get credit when the model has latched onto noise.

**Takeaway:** a Shapley value is a feature's average contribution when the features are added in every possible order,
so that the order does not decide the credit. The values of one applicant add up to the difference between the
prediction and the average prediction, they explain one single prediction, and they describe the model, not the world.
