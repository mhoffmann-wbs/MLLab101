<script>
	import Simulation from './Simulation.svelte';
	import Classification from './Classification.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A model reaches R² = 0.82, or 80 % accuracy. Is that good? The number alone cannot tell you. First ask what a model
that **learned nothing** would score: one that ignores every feature and gives the same answer, or the same kind of
guess, for every row. That is a **baseline**. A real model is only as good as its margin over the baseline, and
sometimes that margin is zero.

scikit-learn has two such models, `DummyRegressor` and `DummyClassifier`. They have the usual `fit` and `predict`, so
they fit into every pipeline, but `fit` only looks at the target column. On this page you are the dummy model twice:
first for a number, then for a class.

---

## Predicting a number: one rent for every apartment

The 30 apartments from [linear regression](../../regression/linear-regression/) again, but this time you may not use
the size. Your whole model is one number, the rent you predict for every apartment, so it is a flat line. In the
**You** mode, drag the handle or use the slider. With **MSE** each error is drawn as a square, with **MAE** as a
stick. The small chart shows the score for every possible constant, and the scoreboard compares yours with the best
constant.

<Simulation />

Switch to **Algorithm** and press the button. Fitting a `DummyRegressor` means averaging the rents. The algorithm
does it one apartment at a time, so you can watch the line settle: after all 30 it predicts 1,160.8 € for every
apartment, with an MSE of 122,151. Its typical miss, √MSE, is about 350 €. Switch the score to MAE and the algorithm
takes the **median** instead, 1,150.5 €, with an MAE of 294.0.

Now show the **linear model**. Its MSE is 22,418, less than a fifth of the baseline's. That ratio is exactly what
**R²** reports: 1 − 22,418 / 122,151 = 0.816. R² is not an absolute grade. It tells you how much of the baseline's
squared error the model removes.

Now switch the example to **Delivery times**: 40 deliveries with their distance and how long they took. Most arrive
within 15 to 45 minutes, but a few got stuck in traffic, up to 102 minutes. Such a target is **skewed**: a long tail
on one side. The two long deliveries pull the mean of the 30 training rows up to 36.8 minutes, while the median stays
at 31. This time the baseline also has to work on new data: it learns its constant from the 30 training rows (filled
dots) and is then scored on 10 test rows it has never seen (hollow dots). Switch **Scored on** to the test rows. The
training mean misses them by a typical 12 minutes, and its R² drops to −0.501. The training median, at 31 minutes,
scores R² = −0.019 there and beats the mean even on the MSE, 105.4 against 155.3.

<TryThis>

- Find the best constant for the MSE by hand. Then compare it with the average rent. Why do they agree?
- Switch to MAE and find the best constant again. Move it between 1,147 € and 1,154 €: why does the MAE stay at 294.0 over that whole stretch?
- Watch R² while you drag. Can a constant ever score above 0? At which constant is it exactly 0?
- Set the constant to 900 €. R² is −0.557. What does a negative R² mean, and can a real model end up there too?
- In **Algorithm** mode, step through the first five apartments. Why does the line jump a lot at first and hardly move at the end?
- Show the linear model and compare its squares with those of the baseline. Which apartments does the size explain well, and which not?
- In **Delivery times**, find the best constant for the MSE and then for the MAE. How far apart are they, and which two deliveries cause the gap?
- Switch to the test rows and drag your constant until it beats the baseline. Why is that not a fair win?
- Which constant would score exactly R² = 0 on the test rows, and why could no model have known it in advance?
- Show the linear model on the test rows. Its R² is 0.208, lower than the 0.333 on the training rows. Is it still worth more than the baseline?

</TryThis>

---

## The best constant and R²

For the MSE, the best constant is the mean of the targets. For the MAE, it is the median:

<Formula tex={String.raw`\arg\min_c \frac{1}{n}\sum_{i=1}^{n} (y_i - c)^2 = \bar y, \qquad \arg\min_c \frac{1}{n}\sum_{i=1}^{n} |y_i - c| = \operatorname{median}(y)`} />

The MSE is a parabola in c, with its lowest point where the errors above and below cancel, at the mean. For the MAE,
raising c by one euro shrinks the error of every apartment above c by one euro and grows the error of every
apartment below by the same amount. So the MAE falls as long as more apartments lie above than below. It is lowest
where the two sides balance: at the median, or anywhere between the two middle values when n is even. Squared errors let one far-off rent pull
the mean, so with skewed targets the two constants move apart. Rents here are roughly symmetric, so they almost
agree. The delivery times have a long tail, and their mean and median lie 5.8 minutes apart.

R² compares any model with the mean baseline:

<Formula tex={String.raw`R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{baseline}}}`} />

The mean scores exactly 0 and every other constant scores below. On the training data, least squares can always fall
back to the mean, so its R² is at least 0. On new data a model can do worse than the mean of the training rents, and
then R² is negative. On test rows, R² compares with the test mean, which no model can know in advance. So even the
baseline scores below 0 there, as the training mean of the delivery times does with −0.501.

---

## Predicting a class: one rule for every part

The 100 parts from the [confusion matrix module](../threshold/) again: 80 good, 20 defective, each with a defect
score from a quality model. Now you are a model that never sees the score. You can only choose a rule that treats
every part the same:

- **Always good**: flag nothing (`strategy="most_frequent"`).
- **Always defective**: flag everything (`strategy="constant", constant=1`).
- **Coin flip**: flag each part with probability ½ (`strategy="uniform"`).
- **By share**: flag each part with the share of defects in the training data, 20 % (`strategy="stratified"`).

Choose a rule and a score. Filled circles are flagged parts, hollow ones pass. For the two random rules, **Draw
again** shows another set of flags. The scoreboard uses the average over all possible draws, so your score does not
depend on luck.

<Classification />

In **Algorithm** mode, the `DummyClassifier` "trains" by counting the classes, five parts per step, until it knows
that 20 % of the parts are defective. That share is all it learns. Then it picks the best rule for your score and
lines it up against the quality model, which flags a part at a score of 0.50 or more.

The table holds the page's main lesson. **Always good** reaches 80 % accuracy without finding a single defect. On
accuracy, the quality model's 94 % is a gain of 14 points over doing nothing, not of 44 points over a coin. On **F1**,
the best blind rule is the opposite one, always defective, at 0.333, because F1 ignores the correctly passed parts.
**Balanced accuracy** gives every blind rule 0.5 on average, whatever it does: it is built so that no rule without
information can beat ½.

<TryThis>

- Choose **Always good** and look at the confusion matrix. Accuracy is 0.800. How many defects does the rule find?
- Switch the score to F1. Which rule wins now, and why does always good drop to 0?
- Try all four rules with balanced accuracy. Why do they all score 0.5?
- Choose **By share** and press **Draw again** a few times. How far does the accuracy of one draw wander around its average of 0.680?
- Why does the by-share rule score worse on accuracy (0.680) than always good (0.800), although it "knows" the share of defects?
- In **Algorithm** mode, compare the quality model with the best rule for each score. On which score is its margin largest?

</TryThis>

---

## What a blind rule scores

When a rule flags every part with probability p, independent of the part, the counts follow from the share π of
positives (here π = 0.2):

<Formula tex={String.raw`\mathbb{E}[\text{accuracy}] = \pi p + (1 - \pi)(1 - p), \qquad \text{balanced accuracy} = \tfrac{1}{2}\bigl(\underbrace{p}_{\text{recall}} + \underbrace{1 - p}_{\text{specificity}}\bigr) = \tfrac{1}{2}`} />

Accuracy is a straight line in p, so the best blind rule is one of the ends: flag nothing (accuracy 1 − π) when
positives are rare. F1 is not linear in the counts, so its average is summed over all possible draws. With p = 1 it is
2π / (1 + π), here 0.333. Every score has its own blind optimum. Before you report a score, find that optimum.

---

## Baselines in practice

- **Fit and score the baseline like any model.** `DummyRegressor` and `DummyClassifier` learn the mean, the median or
  the class shares from the training data and are scored on the test data or with `cross_val_score`. Then the
  comparison is fair.
- **Choose the baseline for your score.** The mean for MSE, the median for MAE, the majority class for accuracy,
  "always positive" for F1. For a forecast, the natural baselines are the
  [naive rules](../../time-series/baselines/): tomorrow like today, or like the same day last year.
- **Add a simple model as a second baseline.** A one-feature linear model or a shallow tree shows how much a complex
  model adds on top of the obvious.
- **Report the margin.** "94 % accuracy" means little. "94 % against 80 % for always good" tells the reader what was
  learned.

**Takeaway:** every score needs a reference point. A baseline ignores the features and predicts the mean, the median or
the majority class. Whatever a model scores beyond that is what it has learned. R² is that comparison built into a
number, and balanced accuracy is a score on which no blind rule can do better than ½.
