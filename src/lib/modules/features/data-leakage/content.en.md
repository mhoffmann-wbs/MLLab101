<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A library wants to know at the checkout desk which loans will come back late, so that it can send a friendly reminder
in advance. It has a table of 120 past loans with the book's pages, how many earlier loans of the member were late,
whether it is exam season, the years of membership, and the **reminder letters sent**. The target is whether the loan
came back late.

A **leak** is any information in the training data that you will not have at the moment you predict. The reminder
column is one: a letter goes out a week after the due date, and only for late loans. In the past table it is filled in,
because every loan has ended. At the desk it does not exist yet.

Whatever the model learns from a leaky column is checked, by an ordinary cross-validation, against rows that contain
the same leak. The score looks wonderful and says nothing about the day the model goes live.

In the **You** mode you choose the columns. Switch each one on or off and use "When is it known?" to check when you
would know it. The scoreboard shows the cross-validated accuracy on the 120 past loans. Then press **Go live: next
month**: the model is fitted on all past loans and has to predict 60 loans of the next month at checkout, where the
reminders are 0 because no letter has been sent. Always predicting "on time" is the reference to beat.

<Simulation />

In the **Algorithm** mode a **greedy forward selection** picks the columns by cross-validated accuracy. It starts with
none and adds the one column that improves the accuracy most, until nothing improves. It takes the reminders first,
since they give a near-perfect score, and then it stops. Then it goes live with the same data as you.

The algorithm did exactly what it was asked. It cannot know which columns exist when the prediction is needed: the
catalogue says nothing about the timing of a column. That knowledge is yours, and here you beat the algorithm.

<TryThis>

- Switch on only the four columns known at checkout. Note the cross-validated accuracy, then go live. Do the two numbers agree?
- Add **reminder letters sent** and compare the cross-validated accuracy before and after. Then go live. Where does the difference come from?
- Use only **reminder letters sent**. Look at the coefficients and the confusion matrix after going live: what does the model predict for every loan?
- Switch everything off and go live. How does "always on time" do on the past loans and on next month's loans, and why do they differ?
- Run the algorithm and watch the candidate bars. What would you have to tell it so that it never picks the reminders?

</TryThis>

---

## The formulas

The accuracy is the share of correct predictions:

<Formula tex={String.raw`\text{accuracy} = \frac{\text{correct predictions}}{n}`} />

The rule that prevents leakage: a column _x_ may be used only if it is known no later than the moment of prediction:

<Formula tex={String.raw`x \text{ allowed} \iff t_{\text{known}}(x) \le t_{\text{predict}}`} />

The model is a logistic regression on the allowed columns:

<Formula tex={String.raw`P(\text{late}) = \sigma\bigl(b + w_1\,\text{pages} + w_2\,\text{prevLate} + \dots\bigr)`} />

**Takeaway:** a score is only worth something if the model sees at test time what it will see in real life. Before you
train, ask for every column: when do I know this? A column that is filled in after the fact makes the past look easy and
fails exactly when you need it. No algorithm can tell you that for you.
