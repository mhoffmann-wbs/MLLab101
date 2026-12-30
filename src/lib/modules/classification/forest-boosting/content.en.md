<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

One tree is a weak, jumpy model: a small change in the data can change its questions completely. The cure is to use
**many trees** instead of one. There are two famous ways to do it, and they are almost opposites.

A **random forest** grows many _deep_ trees at the same time. Each tree sees its own **bootstrap sample**, drawn from the
leaves with replacement, so some leaves appear twice and about a third are left out. The trees are independent, each one
overfits in its own way, and the forest **averages** them. Averaging cancels the noise: the variance goes down.

**Boosting** goes the other way. It builds many _tiny_ trees, here **stumps** with a single question, one after another.
Each new stump is trained on what the model so far still gets wrong, the **residual** y − p of every leaf. A stump alone
is a poor model, but a hundred of them, each correcting the last, bend the boundary into shape: the bias goes down.

In the **Boosting** part, in the **You** mode, you are the booster. The model starts as a constant, the overall share of
variety B. Every leaf wears a ring: the bigger the ring, the larger the residual. Pick a feature, drag the round handle to
a threshold that splits the big rings from the small ones, and read the two steps the stump would add to the log-odds. Press
**Add stump** to keep it. The learning rate η decides how much of each step you take.

<Simulation />

Now switch to **Algorithm**. It does the same thing, but tries every feature and threshold for the best stump at each
stage, 50 times in a row. Press play and watch the shading sharpen while the log loss falls. The dashed line is the log
loss on test leaves that no stump has seen: it stops improving, and with many stages it may creep up again. Small
learning rates need more stages but overfit more slowly.

Then open the **Forest** part. The first six trees of the forest are shown below the big pictures, each with its own
bootstrap sample: the leaves that were not drawn are faded. Every single tree is ragged, but the average is smooth.

<TryThis>

- In **You**, add three stumps by hand, always aiming at the biggest rings. Then press **Use the best stump** and compare its question with yours. How close is your log loss to the one on the scoreboard?
- Set η to 1 and add a few stumps. Then set it to 0.1 and add the same stumps. Which loss is lower after five stumps, and what does it take for the small rate to catch up?
- Ask about **length** for five stumps in a row, then about **width**. Can stumps on one feature draw a diagonal boundary? What about stumps on both?
- In **Algorithm**, set η to 1 and press play. What happens to the test curve? Repeat with η = 0.1.
- In **Forest**, set the number of trees to 1 and compare with the single deep tree. Then raise it step by step. When does the test accuracy stop improving?
- Limit the depth of the forest to 1 or 2. Does averaging still help when each tree is already simple?
- Press **New random run** a few times. How much do the individual trees change, and how much does the forest?
- Switch to **Temperature curve** and add a few stumps with **Use the best stump**. Where does each new step go, and what happens to the bars there? In **Algorithm**, find the stage with the lowest test error for η = 0.3 and for η = 0.5.
- In the **Forest** part of the temperature curve, limit the depth to 3. Does the test error go up or down, and why?

</TryThis>

---

## Boosting a curve

Boosting is not only for classes. Switch the example to **Temperature curve**: with the squared error the residual is
simply y − ŷ, the vertical gap between a reading and the line, and you see it as a bar. A stump cuts the day at one time
and moves the line on each side by the mean residual there, times η. Every stump adds one step, and the line becomes a
staircase that climbs towards the readings.

<Formula tex={String.raw`r_i = y_i - F(x_i), \qquad h(x) = \frac{1}{n_\text{leaf}} \sum_{i \in \text{leaf}} r_i`} />

The model starts at the mean temperature (MSE 27.1 °C²). With η = 0.3, fifty stumps bring the training error down to
0.84 °C², below 1.44 °C², the variance of the noise in the readings: the last stumps follow the noise. The test error is
lowest after 36 stumps (1.57) and rises to 1.79 by stage 50. In the **Forest** part, one deep tree draws a step through
every reading (training error 0, test 3.01). Twenty-five averaged trees give a finer, calmer staircase (test 2.12), and
trees cut off at depth 3 do even better (1.49).

---

## Boosting and averaging

Boosting keeps a score F(x), the log-odds of variety B, which starts at the log-odds of the class share. Each stage adds a
small tree h<sub>m</sub> scaled by the learning rate η:

<Formula tex={String.raw`F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad p(x) = \frac{1}{1 + e^{-F_m(x)}}`} />

The stump is fitted to the residuals of the current model, and every leaf gets one Newton step for the log loss:

<Formula tex={String.raw`r_i = y_i - p_i, \qquad h(x) = \frac{\sum_{i \in \text{leaf}} r_i}{\sum_{i \in \text{leaf}} p_i (1 - p_i)}`} />

The residual y − p is the negative gradient of the log loss, so boosting is gradient descent in the space of functions. A
random forest instead averages B trees, each grown on its own bootstrap sample:

<Formula tex={String.raw`p(x) = \frac{1}{B} \sum_{b=1}^{B} p_b(x)`} />

Averaging B independent trees with variance σ² would give σ²/B. The trees are correlated, because they see the same leaves,
so the gain is smaller, which is why a forest also tries only some of the features at each split.

**Takeaway:** a forest averages many deep, independent trees to reduce variance; boosting adds many shallow trees in
sequence, each fixing the residuals of the others, to reduce bias. Both beat a single tree, and neither needs scaled features.
