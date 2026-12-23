<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Two coffee blends, scored for sweetness and bitterness: the morning blend is sweet and mild, the espresso blend is
bitter. A straight line can separate them, and in fact _many_ lines can. Which one should you trust? The one that stays
as far away from both blends as possible. Picture a street between the two groups: the **support vector machine** (SVM)
picks the line down the middle of the **widest street** that has no coffee on it.

The width of that street is the **margin**. Only the few points on its edges, the **support vectors**, decide where it
runs. Move any other point and nothing changes.

In the **You** mode you control the band. The two handles place the centre line, the slider sets the width. The dashed
lines are the edges of the street. As long as a point lies inside it, the band does not count. Once the street is
clear, the scoreboard compares its width with the widest possible one.

<Simulation />

Now switch on the **outlier**: one espresso sample that tastes like the morning blend. Suddenly no street can be both
clear and correct. The SVM needs a trade-off, a **soft margin**: every point that sits inside the band, or on the wrong
side, pays a penalty, the **hinge loss**. The parameter **C** says how expensive such a violation is. The scoreboard
now shows the objective that the SVM minimises: a wide street (small ‖w‖) plus C times the total penalty.

Switch to **Algorithm**. It fits the SVM and sweeps C from 0.01 to 100. At a small C violations are cheap, so the street
is wide and many points sit in it or on its edges. As C grows, the street narrows and tilts to cut down the penalties, but it can never get the outlier right: it sits among the morning blends. The small charts show the margin width and the number of support vectors for every C.

<TryThis>

- Without the outlier, widen the band until the first point touches an edge. Then rotate the line to gain a little more. Which points end up on the edges?
- Switch to Algorithm and note which points are circled. Only these few points decide the band: all the others could vanish and the street would stay. How many are there, and how many do you need to touch the edges yourself?
- Switch on the outlier and keep C at 1. Can you beat the algorithm's objective? Then lower C to 0.01 and again to 100. How does the best band change?
- In Algorithm mode, play the C sweep. How does the margin width change with C, and how many support vectors does the band have at 0.01 and at 100?
- Why does a large C make the fit sensitive to a single unusual sample?

</TryThis>

## The margin and the hard-margin problem

A linear classifier computes the score f(x) = b + w·x and predicts class 1 where it is positive. The points with
f = +1 and f = −1 form the edges of the band, and the distance between them is the **margin width**:

<Formula tex={String.raw`\text{width} = \frac{2}{\lVert w \rVert}`} />

Your band maps to (w, b) as follows. The line through your two handles is f = 0. Its normal gives the direction of w,
pointing to the espresso side. The width you set fixes the length, ‖w‖ = 2 / width. With labels y = −1 for the morning
and y = +1 for the espresso blend, a wide street without any point inside means:

<Formula tex={String.raw`\min_{w,\,b}\ \tfrac12 \lVert w \rVert^2 \quad\text{subject to}\quad y_i\,(b + w \cdot x_i) \ge 1 \ \text{ for all } i`} />

Minimising ‖w‖ is the same as maximising the width 2/‖w‖.

## The soft margin

When the data cannot be separated, each violation gets a hinge loss, the amount by which a point falls short of its side
of the band:

<Formula tex={String.raw`\min_{w,\,b}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^{n} \max\bigl(0,\ 1 - y_i\,(b + w \cdot x_i)\bigr)`} />

A point outside the band costs nothing. Inside the band the loss is between 0 and 1, and on the wrong side it exceeds 1.
A small C favours a wide margin and tolerates violations, a large C favours few violations and accepts a narrow margin.

**Takeaway:** an SVM is a line with the widest possible street around it. Only the support vectors on the edges matter,
and C sets how much the street may be bent by points that do not fit.
