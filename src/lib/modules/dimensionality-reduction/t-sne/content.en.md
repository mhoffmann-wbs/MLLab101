<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import MapHides from './MapHides.svelte';
	import UmapCompare from './UmapCompare.svelte';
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

## What the map hides

The digits have 196 dimensions, so you cannot check the map against the original. Below the input has only two, and
you can see both side by side. The first three examples each test one of the warnings above, and one number compares the input with
the map. The fourth shows what t-SNE does better than PCA. The colours show the groups the points were drawn from; t-SNE never sees them.

<MapHides />

- **Group sizes.** The wide group is about 8 times as spread out as the tight one. On the map, at perplexity 30, both
  come out about the same size (ratio about 1.0); even at 100 the ratio is only about 1.6. Every point looks for about
  as many neighbours as the perplexity says, and finds them at whatever distance they are.
- **Distances.** The far gap is 4 times the near gap. At perplexity 5 the map spaces the three groups evenly (ratio
  about 1.0), at 30 it is about 1.3. Only at 100, close to the 120 points, does each point see far enough to bring most
  of the gap back (about 3.5).
- **Pure noise.** One round cloud has no groups, and K-Means on it reaches a best silhouette of about 0.35. On the map
  at perplexity 5 it reaches about 0.6: chance clumps have become islands that look like clusters. At 100 the map is
  back to a single, slightly clumpy cloud.
- **Swiss roll.** A flat sheet rolled up in 3-D. This input cannot be drawn directly, so the left plot shows its PCA,
  the best flat view a linear projection can give. It looks along the axis of the roll: the spiral is visible, but the
  height is gone, so points from the bottom and the top of the sheet land on top of each other: of each point's 10
  nearest neighbours on the unrolled sheet, only 49 % are also its nearest on the PCA map. The t-SNE map at perplexity
  30 keeps about 85 %. It follows the sheet, though it may tear it into strips; what it keeps are the neighbourhoods,
  not the overall shape.

The Python snippet runs scikit-learn on the same points. Its numbers are close to the app's but not identical: with the
default step size every t-SNE run is chaotic, and tiny rounding differences grow over 1000 iterations.

<TryThis>

- In **Group sizes**, compare the two plots at perplexity 30. If you only had the map, what would you guess about the two groups?
- Switch to perplexity 100. How much of the size difference comes back?
- In **Distances**, run perplexity 5, 30 and 100. At which one could you tell from the map which group is the far one?
- In **Pure noise**, run perplexity 5. How many "clusters" do you see? Then run 100. What would you conclude from each map?
- In **Swiss roll**, follow the colours from blue to orange on both plots. Where does PCA put the two ends of the roll, and where does t-SNE?

</TryThis>

## UMAP for comparison

**UMAP** (uniform manifold approximation and projection) draws the same kind of map, from the same idea: neighbours in
the pixels should be neighbours on the map. It gets there by a different route:

- Instead of a perplexity, every digit looks at a fixed number of nearest neighbours, `n_neighbors`. The nearest one
  gets the weight 1, the others less, so that the weights add up to log2 of `n_neighbors`. The two directions are then
  joined: a pair counts as connected if either digit has the other among its neighbours. The result is a **graph**
  with only a few edges per digit, not a weight for every pair.
- On the map, two points at distance d are similar by 1 / (1 + a·d^(2b)), a curve like t-SNE's Student t whose shape
  comes from `min_dist`: how close points may get before they count as the same.
- The layout pulls the two ends of every edge together and pushes each digit away from a few **random** digits,
  instead of pushing every pair apart. Its cost grows with the number of edges, not with the number of pairs.

Both maps below start from the PCA map and run at the same time. Choose `n_neighbors` and `min_dist`, then press
**Run both**.

<UmapCompare />

- **The groups are the same.** Both maps separate the ten digits, and both put 4, 7 and 9 close together. UMAP packs
  each group tighter and leaves more empty space between them.
- **Nearest neighbours:** with `n_neighbors` 15, the nearest neighbour on the UMAP map shows the same digit for about
  78 % of the digits, on the t-SNE map for 85 %, in the pixels for 85.8 %. With 5 neighbours UMAP reaches about 82 %,
  with 50 only about 73 %: more neighbours make the map coarser, like a higher perplexity. umap-learn lands at the same
  values; single runs differ by a percentage point or two.
- **`min_dist`** changes how tight the groups are, not which ones form. With 0 the digits pile up into dense clumps,
  with 0.5 they spread out and the agreement falls to about 70 %.
- **Speed:** with 600 digits, UMAP's optimisation is already a few times faster here, but both finish within
  seconds. The real difference comes with large data: UMAP's work per
  epoch grows with the edges of its graph, exact t-SNE's with all pairs. With approximate neighbours, umap-learn maps
  millions of points.
- **New points:** umap-learn has a `transform` that places new data on an existing map; scikit-learn's TSNE has none.
- **Everything in "What the map hides" also holds for UMAP:** group sizes and the distances between groups are not
  reliable. Much of the coarse layout comes from the start, and both maps here start from PCA.

<TryThis>

- Run with `n_neighbors` 5, 15 and 50. Which digits merge first as the number of neighbours grows?
- Set `min_dist` to 0 and then to 0.5. Does the agreement change much? Do the groups change, or only their size?
- Compare where the 3s, 5s and 8s lie on both maps. Which pairs of digits touch on both?

</TryThis>

The weight of an edge from digit i to its neighbour j (ρ_i is the distance to the nearest neighbour, σ_i is chosen so
that the weights of the k neighbours add up to log2 k), the union of both directions, and the similarity on the map:

<Formula tex={String.raw`w_{j\mid i} = \exp\!\left(-\frac{d_{ij} - \rho_i}{\sigma_i}\right), \qquad w_{ij} = w_{j\mid i} + w_{i\mid j} - w_{j\mid i}\, w_{i\mid j}, \qquad q_{ij} = \frac{1}{1 + a \lVert y_i - y_j\rVert^{2b}}`} />

UMAP minimises the cross-entropy between w and q. The first term pulls connected points together, the second pushes
unconnected ones apart:

<Formula tex={String.raw`\mathrm{CE} = \sum_{i \neq j} w_{ij} \log\frac{w_{ij}}{q_{ij}} + \left(1 - w_{ij}\right) \log\frac{1 - w_{ij}}{1 - q_{ij}}`} />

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
