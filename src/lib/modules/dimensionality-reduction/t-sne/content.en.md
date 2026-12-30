<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import MapHides from './MapHides.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A colour on a screen is three numbers: how much red, green and blue it has, each from 0 to 255. So every colour is a
point in a space with three dimensions, and two colours that look alike have similar numbers, so they are close in that
space. A map has only two dimensions, so some of that closeness has to give. **t-SNE** (t-distributed stochastic
neighbour embedding) draws such a map with one goal: **points that are neighbours in the original space should be
neighbours on the map**. Unlike PCA, it does not keep directions or large distances, only who is close to whom.

Below are 24 colour swatches, scattered at random: reds, yellows, greens and blues in a few shades each, and one purple.
In the **You** mode, you are the algorithm. Drag the swatches until similar colours sit side by side. Click a swatch to
see its neighbours: grey lines go to the swatches that are close to it in RGB, thicker for closer ones. The panel on the
right lists its five closest swatches **in RGB** and its five closest swatches **on your map**. Your job is to make the
two lists agree for every swatch. The panel also shows the selected swatch's three RGB values.

The scoreboard measures how well you did with the **KL divergence** between the neighbourhoods in RGB (P) and on your
map (Q). It is 0 only if every swatch "sees" the others on the map exactly as it sees them in RGB. Two more controls:

- **Map size** stretches your whole map without moving anything on screen. That changes the score, because t-SNE
  measures closeness in map units. **Best size for your layout** finds the best stretch for you.
- **Forces** draws an arrow on every swatch: the direction t-SNE would push it right now, and how hard.

<Simulation />

Switch to **Algorithm**. t-SNE treats every pair of points as a spring. Pairs that are closer in the original space than
on the map (p &gt; q) pull together, and pairs that are closer on the map (p &lt; q) push apart. Each iteration moves
every point a little along the sum of its springs, which is exactly the arrow you saw under **Forces**.

Two details make this work. scikit-learn starts from **tiny random coordinates**, all within a ten-thousandth of the
centre, so that nothing is far apart yet. Then, for the first 250 iterations, it multiplies every pull by 12. This
**early exaggeration** lets the groups form while the points can still pass each other. You can see the switch at
iteration 250 in the KL curve. Starting from your map works too, although points that start far apart barely feel each
other at first: the springs of the Student t-distribution get weak with distance.

Every random start lands on a different map: the groups end up in other places, turned or mirrored. That does not matter,
because the score only depends on who is close to whom. But some runs get stuck with a clearly worse score, for example
when a group splits in two, or a point is flung far away from its group and the weak long springs cannot pull it back.
That is why the scoreboard keeps the best of five runs. At a very low perplexity a run can even come apart after the
exaggeration: the step sizes keep growing, the points overshoot, the map flies apart, and scikit-learn stops early with a
much worse score. Its own runs on these colours do this too, about 2 in 5 at perplexity 2.

A run also ends when it reaches its limit of iterations, `max_iter`, which is 1000 in scikit-learn. That is not
convergence: some runs are still improving, others sit on a plateau for hundreds of iterations and then find a much
better map. At perplexity 15, for example, many runs stand at a KL of about 0.15 after 1000 iterations and drop to 0.03
later. **Max. iterations** lets a run go on to 2000 or 5000, and the scoreboard's five runs use the same limit.

The **perplexity** sets how many neighbours count for each point. Each point spreads a bell curve over the others,
narrow where the neighbours are close and wide where they are far, and the perplexity fixes its width so that it covers
about that many points. With perplexity 2, only the two or three nearest points matter. With 15, a point cares about
most of its own group and a few others.

The **Grouping** slider changes the colours themselves. At 1 they form the four groups. At 0 the 24 colours run evenly
around the colour circle, all equally bright and saturated, and each is the same distance in RGB from its two neighbours
in hue. Now there are no groups, only a closed loop, and t-SNE draws it as a ring: at perplexity 2 every colour sees
little more than its two neighbours, and a chain without ends closes on the map. Raise the grouping a little and the
ring tears into arcs, then into groups. A higher perplexity holds the loop together longer: at 15 the groups still sit
around a circle.

The colour wheel above the map shows each colour at its hue (the angle) and lightness (the distance from the centre).
You can also drag the swatches on it: around the wheel to change the hue, in or out to change the lightness. That way
you can build your own sets, for example two groups, a half circle or a ring with a gap.

Colours are an easy start because you can judge closeness by eye. Switch the example to **Digits** for the real use of
t-SNE: 24 handwritten digits of 14×14 pixels (eight zeros, ones and sevens). Each is a point with 196 dimensions, one per
pixel. Two images that look alike have similar pixels, but you can no longer see the space, only the map. The task, the
score and the algorithm stay the same.

<TryThis>

- Sort the swatches into four groups by eye, then press **Best size for your layout**. How much of the gap to t-SNE is
  left? Now order each group from dark to light. Which helps more?
- Turn on **Forces** and follow the longest arrows for a while. Is that what t-SNE does?
- Where does the purple belong? Click it. Are its closest colours in RGB reds or blues? Compare its three numbers with
  theirs: which of them does it share?
- Set **Grouping** to 0 and the perplexity to 2. Can you lay out the ring by hand? Then let t-SNE run from a random
  start.
- Raise the grouping in steps of 0.1, once at perplexity 2 and once at 15. When does the ring break up?
- Set **Grouping** to 0 and drag three neighbouring colours on the wheel to the far side, so the ring has a gap. What
  does t-SNE draw now?
- In **Algorithm** mode, press **Random start** a few times. Do the maps look the same? Do their scores differ?
- Set the perplexity to 2 and press **Random start** several times. Some runs stop early with a much higher KL. What do
  their map and KL curve look like?
- Step through the run to iteration 250 and watch the KL curve. What happens to the score when the exaggeration stops?
- Switch to **Digits**. One seven ends up among the ones. Find it and click it. Which digits are its closest in pixels,
  and what do their images have in common with it?

</TryThis>

---

## All 600 digits

Back to the digits: the same algorithm on all 600 of them, 60 of each, next to PCA. Both maps start from the same place:
scikit-learn starts t-SNE from the PCA map, shrunk to tiny coordinates. Press **Run t-SNE** and watch the groups
separate. The numbers below the maps check one thing for every digit: does its nearest neighbour show the same digit? In
the 196 pixels that is true for 85.8 % of the digits. On the PCA map only for 32.8 %, because two directions cannot
separate ten digits. On the t-SNE map it is about as high as in the pixels. At perplexity 5 and 30 a run never converges
by scikit-learn's rules and would go on to the limit of 100,000 iterations, several minutes. It gains nothing that you
could see: after 5,000 iterations the KL still changes in the second decimal, the agreement by a tenth of a percent at
most. Press **Pause** once the map looks settled.

<AllDigits />

What you can and cannot read from a t-SNE map:

- **You can read the neighbourhoods.** Digits next to each other on the map are similar in pixels. The groups of digits are real: the map did not know the labels, and the colours were added afterwards. Small
  islands at a low perplexity need not be (see below).
- **You cannot read the sizes of the groups.** Every digit gets about the same number of neighbours (the perplexity), so a
  tight group and a spread-out group end up with similar sizes on the map.
- **You cannot read the distances between groups.** Once two groups are apart, t-SNE barely cares how far. Rerun from a
  random start and see the groups change places.
- **The perplexity changes the picture.** With 5, the groups split into small islands of very similar digits. With 100,
  each digit sees a sixth of all digits, the map keeps more of the coarse layout, and the islands merge.

So use t-SNE to look at data and to find questions, not to measure things. The positions on the map are not features:
there is no `transform` for new data in scikit-learn's TSNE, because a new point would need a new map.

---

## What the map hides

The digits have 196 dimensions, so you cannot check the map against the original. The inputs below are simple enough
that you know what they hold, and you can see them next to the map. The first three examples each test one of the
warnings above, the fourth adds one about shapes, and one number compares the input with the map. The Swiss roll shows
what t-SNE does better than PCA, and the knot that two runs can disagree. The colours show the groups the points were
drawn from; t-SNE never sees them.

<MapHides />

- **Group sizes.** The wide group is about 8 times as spread out as the tight one. On the map, at perplexity 30, both
  come out about the same size (ratio about 1.0); even at 100 the ratio is only about 1.6. Every point looks for about
  as many neighbours as the perplexity says, and finds them at whatever distance they are.
- **Distances.** The far gap is 4 times the near gap. At perplexity 5 the map spaces the three groups evenly (ratio
  about 1.0). At 50 the run converges at about 2.1, half the true ratio, and at 100, close to the 120 points, at about
  3.5. At 30 it never converges: the far group keeps drifting away, and the ratio depends only on how long the run goes,
  about 1.3 after 1,000 iterations, 2.1 after 5,000 and 4.6 after 100,000, more than the true 4. Switch to **200**
  points per group: now even 100 is only half a group, and the map spaces the groups evenly at every perplexity (about
  1.0). The perplexity a map needs grows with the size of its groups, and when the groups differ in size, no single
  value may suit them all.
- **Pure noise.** One round cloud has no groups, and K-Means on it reaches a best silhouette of about 0.35. On the map
  at perplexity 5 it reaches about 0.6: chance clumps have become islands that look like clusters. At 100 the map is
  back to a single, slightly clumpy cloud. Switch to **100** dimensions, and the left plot shows the first two of
  them. In 100 dimensions almost all points lie about equally far apart, so there are no chance clumps to blow up: at 5
  the map is an even cloud (about 0.36, no clumpier than the input), and only at 2 does it clump a little.
- **Group in a group.** Two groups around the same centre in 50 dimensions, the inner one 50 times tighter: in the
  input the outer group is about 50 times as spread out. On the map at 30 the tight group sits in the middle, but at
  between a third and half the size of the wide one (ratio about 2.4). At 50 the wide group turns into a ring around it.
  The input has no ring: a ring on a map can be a cloud around a denser core. At 100 the inner group collapses to a dot.
- **Swiss roll.** A flat sheet rolled up in 3-D. The left plot shows it in 3-D: drag it (or use the arrow keys) to turn
  it. Switch **Left plot** to **PCA** for the best flat view a linear projection can give. It looks along the axis of
  the roll: the spiral is visible, but the height is gone, so points from the bottom and the top of the sheet land on
  top of each other: of each point's 10 nearest neighbours on the unrolled sheet, only 49 % are also its nearest on the
  PCA map. The t-SNE map at perplexity 30 keeps about 85 %. It follows the sheet, though it may tear it into strips;
  what it keeps are the neighbourhoods, not the overall shape.
- **Knot.** A trefoil knot is a closed loop in 3-D that winds around itself; turn it on the left to see how. At
  perplexity 2 each point sees little more than its two neighbours along the loop, and the map tears it (the number
  counts the tears). Press **Random start** a few times: every run tears it in different places. Runs that go on long
  enough often close the loop again, but not all of them, so two runs can disagree. From 30 on, every run soon settles
  on the same closed loop. When runs disagree, do not trust any single one of them.

Every map above needs its iterations. A run here goes on until it converges by scikit-learn's rules, until you press
**Pause**, or until a limit of 100,000 iterations (a hundred times scikit-learn's default `max_iter`). From perplexity
30 up most runs converge within a few thousand. At 2 and 5 they never do: the map keeps growing and the KL keeps
creeping down, so those runs go on until you stop them. Pausing also scores the map as it is. The Python snippets stop
at 5000 iterations, so that they finish in reasonable time. Press **Pause** during the first 250, the early
exaggeration: the groups are still squeezed together, and the map looks nothing like the finished one. scikit-learn
always runs at least 250 iterations (`max_iter` cannot be lower), but a run stopped soon after that can still look
pinched. If a map looks odd, run it longer before you read it.

The Python snippet runs scikit-learn on the same points. Its numbers are close to the app's but not identical: with the
default step size every t-SNE run is chaotic, and tiny rounding differences grow over thousands of iterations.

<TryThis>

- In **Group sizes**, compare the two plots at perplexity 30. If you only had the map, what would you guess about the two groups?
- Switch to perplexity 100. How much of the size difference comes back?
- In **Distances**, run perplexity 5, 30 and 100. At which one could you tell from the map which group is the far one?
- In **Distances**, switch to 200 points per group and run perplexity 100. Can you still tell which group is the far one?
- In **Pure noise**, run perplexity 5. How many "clusters" do you see? Then run 100. What would you conclude from each map?
- Still in **Pure noise**, switch to 100 dimensions and run perplexity 2 and 5. Does the noise still look clustered?
- In **Group in a group**, run perplexity 5, 30 and 50. If you only had the map at 50, what would you guess the wide
  group looks like?
- In **Swiss roll**, follow the colours from blue to orange on both plots. Where does PCA put the two ends of the roll, and where does t-SNE?
- In **Knot**, turn the 3-D plot until the loop no longer crosses itself on the screen. Can you? Then compare the map
  at 30 with **From above**.
- In **Knot**, set the perplexity to 2 and press **Random start** five times. How many different maps do you get? Do
  the same at 30.
- In **Distances** at perplexity 30, press **Pause** at about 1,000, 5,000 and 20,000 iterations. What does the gap
  ratio say each time? Which of the three would you report?
- In any example, press **Pause** at about iteration 100, then at 300. How far is each from the finished map?

</TryThis>

---

## UMAP for comparison

**UMAP** draws the same kind of map by a different route: it ties every digit to a fixed number of nearest neighbours,
which gives a sparse graph instead of a weight for every pair, and then lays out the graph with pulls along its edges
and pushes from a few random points. Its work grows with the number of edges, not with the number of pairs. In the
[UMAP module](../umap/) you untangle such a graph by hand and race UMAP against t-SNE on all 600 digits.

---

## The key formulas

Every point i spreads a Gaussian over the others. Its width σ_i is chosen so that the **perplexity**, the effective
number of neighbours, has the value you set:

<Formula tex={String.raw`p_{j\mid i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)}, \qquad 2^{-\sum_j p_{j\mid i} \log_2 p_{j\mid i}} = \text{perplexity}`} />

The two directions are averaged, so every pair gets one probability that sums to 1 over all pairs (n points):

<Formula tex={String.raw`p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}`} />

On the map, a Student t-distribution with one degree of freedom does the same for all pairs at once. Its heavy tails let
dissimilar points sit far apart without much cost:

<Formula tex={String.raw`q_{ij} = \frac{\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}}{\sum_{k \neq l} \left(1 + \lVert y_k - y_l\rVert^2\right)^{-1}}`} />

t-SNE moves the map points y to minimise the KL divergence, and its gradient is the sum of the springs:

<Formula tex={String.raw`\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}, \qquad \frac{\partial\, \mathrm{KL}}{\partial y_i} = 4 \sum_{j} \left(p_{ij} - q_{ij}\right) \frac{y_i - y_j}{1 + \lVert y_i - y_j\rVert^2}`} />

**Takeaway:** t-SNE draws a map that keeps neighbours together. You can do it by hand for 24 colours or digits by making each
point's closest points on the map match its closest points in the original space; t-SNE does the same with springs, for any number of points.
Trust its neighbourhoods and clusters, not the sizes, the gaps or the axes.

<MnistCredit />
