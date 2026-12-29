<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A handwritten digit of 14×14 pixels is a point in a space with 196 dimensions. Two images that look alike have similar
pixels, so they are close in that space. You cannot look at 196 dimensions, but you can look at a map. **t-SNE**
(t-distributed stochastic neighbour embedding) draws such a map with one goal: **digits that are neighbours among the
pixels should be neighbours on the map**. Unlike PCA, it does not keep directions or large distances, only who is close
to whom.

Below are 24 digits: eight zeros, eight ones and eight sevens, scattered at random. In the **You** mode, you are the
algorithm. Drag the digits until look-alikes sit side by side. Click a digit to see its neighbours: blue lines go to the
digits that are close to it in pixels, thicker for closer ones. The panel on the right lists its five closest digits
**in pixels** and its five closest digits **on your map**. Your job is to make the two lists agree for every digit.

The scoreboard measures how well you did with the **KL divergence** between the neighbourhoods in pixels (P) and on your
map (Q). It is 0 only if every digit "sees" the others on the map exactly as it sees them in the pixels. Two more
controls:

- **Map size** stretches your whole map without moving anything on screen. That changes the score, because t-SNE
  measures closeness in map units. **Best size for your layout** finds the best stretch for you.
- **Forces** draws an arrow on every digit: the direction t-SNE would push it right now, and how hard.

<Simulation />

Switch to **Algorithm**. t-SNE treats every pair of digits as a spring. Pairs that are closer in pixels than on the map
(p &gt; q) pull together, and pairs that are closer on the map than in pixels (p &lt; q) push apart. Each iteration moves every
digit a little along the sum of its springs, which is exactly the arrow you saw under **Forces**.

Two details make this work. scikit-learn starts from **tiny random coordinates**, all within a ten-thousandth of the
centre, so that nothing is far apart yet. Then, for the first 250 iterations, it multiplies every pull by 12. This
**early exaggeration** lets the groups form while the digits can still pass each other. You can see the switch at
iteration 250 in the KL curve. Starting from your map works too, although digits that start far apart barely feel each
other at first: the springs of the Student t-distribution get weak with distance.

Every random start lands on a different map: the groups end up in other places, turned or mirrored. That does not matter,
because the score only depends on who is close to whom. But some runs get stuck with a clearly worse score, for example
when a group splits in two, or a digit is flung far away from its group and the weak long springs cannot pull it back. That is why the scoreboard keeps the
best of five runs.

The **perplexity** sets how many neighbours count for each digit. Each digit spreads a bell curve over the others,
narrow where the neighbours are close and wide where they are far, and the perplexity fixes its width so that it covers
about that many digits. With perplexity 2, only the two or three nearest digits matter. With 15, a digit cares about
most of its own group and a few others.

<TryThis>

- Sort the digits into three groups by eye, then press **Best size for your layout**. How much of the gap to t-SNE is
  left? Now click a few digits and fix the neighbours inside the groups. Which helps more?
- Turn on **Forces** and follow the longest arrows for a while. Is that what t-SNE does?
- One seven ends up among the ones. Find it and click it. Which digits are its closest in pixels, and what do their
  images have in common with it?
- In **Algorithm** mode, press **Random start** a few times. Do the maps look the same? Do their scores differ?
- Set the perplexity to 2 and press **Random start** several times. Some runs end with a much higher KL. What does their
  map look like?
- Step through the run to iteration 250 and watch the KL curve. What happens to the score when the exaggeration stops?

</TryThis>

## All 600 digits

The same algorithm on all 600 digits, 60 of each, next to PCA. Both maps start from the same place: scikit-learn starts
t-SNE from the PCA map, shrunk to tiny coordinates. Press **Run t-SNE** and watch the groups separate. The numbers below
the maps check one thing for every digit: does its nearest neighbour show the same digit? In the 196 pixels that is true
for 85.8 % of the digits. On the PCA map only for 32.8 %, because two directions cannot separate ten digits. On the t-SNE
map it is about as high as in the pixels.

<AllDigits />

What you can and cannot read from a t-SNE map:

- **You can read the neighbourhoods.** Digits next to each other on the map are similar in pixels. Groups that appear are
  real: the map did not know the labels, and the colours were added afterwards.
- **You cannot read the sizes of the groups.** Every digit gets about the same number of neighbours (the perplexity), so a
  tight group and a spread-out group end up with similar sizes on the map.
- **You cannot read the distances between groups.** Once two groups are apart, t-SNE barely cares how far. Rerun from a
  random start and see the groups change places.
- **The perplexity changes the picture.** With 5, the groups split into small islands of very similar digits. With 100,
  each digit sees a sixth of all digits, the map keeps more of the coarse layout, and the islands merge.

So use t-SNE to look at data and to find questions, not to measure things. The positions on the map are not features:
there is no `transform` for new data in scikit-learn's TSNE, because a new point would need a new map.

## The key formulas

Every digit i spreads a Gaussian over the others. Its width σ_i is chosen so that the **perplexity**, the effective
number of neighbours, has the value you set:

<Formula tex={String.raw`p_{j\mid i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)}, \qquad 2^{-\sum_j p_{j\mid i} \log_2 p_{j\mid i}} = \text{perplexity}`} />

The two directions are averaged, so every pair gets one probability that sums to 1 over all pairs (n points):

<Formula tex={String.raw`p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}`} />

On the map, a Student t-distribution with one degree of freedom does the same for all pairs at once. Its heavy tails let
dissimilar digits sit far apart without much cost:

<Formula tex={String.raw`q_{ij} = \frac{\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}}{\sum_{k \neq l} \left(1 + \lVert y_k - y_l\rVert^2\right)^{-1}}`} />

t-SNE moves the map points y to minimise the KL divergence, and its gradient is the sum of the springs:

<Formula tex={String.raw`\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}, \qquad \frac{\partial\, \mathrm{KL}}{\partial y_i} = 4 \sum_{j} \left(p_{ij} - q_{ij}\right) \frac{y_i - y_j}{1 + \lVert y_i - y_j\rVert^2}`} />

**Takeaway:** t-SNE draws a map that keeps neighbours together. You can do it by hand for 24 digits by making each digit's
closest digits on the map match its closest digits in pixels; t-SNE does the same with springs, for any number of points.
Trust its neighbourhoods and clusters, not the sizes, the gaps or the axes.

<MnistCredit />
