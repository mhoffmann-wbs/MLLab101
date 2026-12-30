<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A linear model draws a straight line (or a flat plane) in its columns, and nothing more. But the columns do not have
to be the raw inputs. A bike station records the temperature **t** and whether it is a weekend (**w** = 1) or a
workday (**w** = 0). Rentals rise with the temperature and drop again when it gets hot, which is a bend, and weekends
react more strongly to the temperature, which is a different slope. A line in t and w can do neither.

So add columns. A column **t²** lets the line bend, and a column **t·w** lets the weekend have its own slope. The
model is still _linear in its weights_, so the fit works exactly as before. Only the picture in t changes: it is
no longer a line.

In the **You** mode you build the columns. Switch the chips on and off, and the model fits the best weights for
exactly these columns on the 40 training hours (filled marks). The 20 test hours (hollow marks) are held back.
Circles are workdays, squares are weekends, and your model draws two curves: solid for workdays, dashed for weekends.
The scoreboard compares your test error with the one of the algorithm. You can also show the true curve the data was
generated from.

<Simulation />

Now switch to **Algorithm**. Instead of picking columns one by one, `PolynomialFeatures` generates all of them up to a
degree: for degree 2 on t and w these are t, w, t², t·w and w². Raise the degree and the list grows quickly, 20
columns at degree 5, while the training error only falls. The test error drops sharply when t² and t·w come in, then
barely moves: the data holds about 10 rentals of noise that no column can explain. The switch **only interactions**
keeps t·w but drops the powers, so you can see what each family of columns contributes.

<TryThis>

- Start with t and w only. How far is the test error from the noise level of about 10, and why can the two straight, parallel lines not do better?
- Switch on t². Which of the two scores improves, and how do the curves change? Then add t·w and compare the solid and the dashed curve.
- Switch on the true curve. Which of its two features did you have to add to get close to it?
- Add w² next to w. What happens to the scores and to the weights? Why are the two columns the same?
- In **Algorithm** mode, raise the degree from 2 to 5. Is the small gain in test error worth 15 more columns? Compare with the interactions-only switch.

</TryThis>

---

## The formulas

With the columns t, w, t² and t·w, the model is

<Formula tex={String.raw`\hat y = b + \beta_1\,t + \beta_2\,w + \beta_3\,t^2 + \beta_4\,t\,w`} />

Every term is a column times a weight, so it is a linear model in the weights, however bent it looks in t. To see what
the columns do, take the slope in t:

<Formula tex={String.raw`\frac{\partial \hat y}{\partial t} = \beta_1 + 2\,\beta_3\,t + \beta_4\,w`} />

The term 2·β₃·t makes the slope change with the temperature (the bend). The term β₄·w adds a fixed amount to the
slope on weekends: the interaction gives the weekend its own slope. `PolynomialFeatures(degree=d)` generates every
product of the inputs whose exponents add up to at most d.

**Takeaway:** a linear model is only as flexible as its columns. Squares give it bends, products give it
interactions, and the algorithm stays the same. More columns also mean more room to chase noise, so check them on
test data.
