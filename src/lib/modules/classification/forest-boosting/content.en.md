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

</TryThis>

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
