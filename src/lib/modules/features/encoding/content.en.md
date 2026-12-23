<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A linear model multiplies numbers by weights, but "district" is a name: Harbour, Hillside, Market, Station. Before
the model can use it, you have to turn the name into numbers. This is **encoding**, and the way you do it decides
what the model can learn.

The quick way is an **ordinal code**: one number per district, such as 0, 1, 2, 3 in alphabetical order. The model
gets a single new column and a single weight w₂, so a district is shifted by w₂ × its code. That has two
consequences. Equal gaps between codes force equal gaps in rent, and the _order_ of the codes matters, although
the names have no natural order.

In the **You** mode you are the encoder. Each district has a dot on a number line from −3 to 3: drag it to change
that district's code. Every time you move a dot, the model is fitted again, with size and code as the two
features, and you see the four parallel lines it draws, one per district, plus R² and RMSE. Your goal is to beat
the alphabetical order. Does it help to move a district up or down? And what happens if you also stretch the gaps?

<Simulation />

Switch to **Algorithm** to see **one-hot encoding**. Instead of one column with codes, each district gets its own
column with a 1 for flats in that district and a 0 otherwise. The model now learns one shift per district, with
no order and no spacing imposed. The table shows the encoded rows, the bars the learned shifts, and the "show the
true premiums" switch reveals what the rents were generated with, to compare.

Drop the first column and Harbour becomes the baseline: the intercept now describes Harbour, and every other
coefficient is a difference from Harbour. Keep all four columns and they always add up to 1, the same information
as the intercept (the _dummy variable trap_). The fit stays the same in both cases, only the way the shift is split
between intercept and columns changes.

<TryThis>

- Look at the alphabetical codes 0, 1, 2, 3 and the R² of size alone. How much does the ordinal code add, and how much of the gap to one-hot is still missing?
- Swap two districts' codes and watch R² change. Which order is best, and what does it say about the true rents of the districts?
- Place the codes in the order and with the spacing of the true premiums. Hint: Station is cheapest and Hillside dearest; the gaps are not equal. Can you reach the algorithm's score and see the "matched" note?
- Shift every code by the same amount, or multiply them all by 2. Does the fit change? What changes in the equation?
- In **Algorithm** mode switch between dropping nothing and the first column. Which numbers change and which stay the same? Reveal the true premiums and compare them with the "vs. Market" column.

</TryThis>

## The formulas

With an ordinal code, a district contributes one number, the same weight times a different code each time:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{size} + w_2\,\text{code}(\text{district})`} />

With one-hot encoding the model has a weight β for every district, and the indicator [district = k] is 1 for
that district and 0 otherwise:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{size} + \sum_{k} \beta_k\,[\text{district} = k]`} />

Both are linear models, and both give four parallel lines with slope w₁. The ordinal code can only place the
lines at w₂ × code, so the offsets between lines are tied to the gaps between codes. One-hot can place each line
anywhere. With all four columns, the indicators sum to 1, so b and the β_k can be shifted against each other
without changing a prediction. With one column dropped, this redundancy is gone.

**Takeaway:** a number you give to a name is an assumption about its order and spacing. Choose codes only when the
categories really are ordered with meaningful gaps, and use one-hot encoding when they are not.
