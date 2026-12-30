<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import UmapCompare from './UmapCompare.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

**UMAP** (uniform manifold approximation and projection) draws the same kind of map as t-SNE: handwritten digits that
are neighbours among their 196 pixels should be neighbours on the map. It gets there in two clear steps.

1. **Build a graph.** Every digit looks at its `n_neighbors` nearest digits (itself included, as umap-learn counts) and
   ties itself to them. The nearest one gets the weight 1, the others less, so that the weights add up to log₂ of
   `n_neighbors`. A digit in a crowded spot and a digit far from everyone get the same total, because the weights are
   measured from the nearest neighbour onwards (ρ) and spread with a width (σ) chosen for each digit. Then the two
   directions are joined: if one digit picked the other, they are tied, and more strongly if both did.
2. **Lay out the graph.** Place the digits on a flat map so that tied digits sit close together and untied ones apart.

The graph is the whole input to the second step. Once it is built, the pixels play no further part.

Below are 24 digits, eight ones, eight fours and eight eights, with their graph for `n_neighbors` 5. In the **You**
mode, step 2 is your job: drag the digits until the graph is untangled. Click a digit to see how its edges were made:
its distance to the nearest neighbour (ρ), its width (σ), the weights of the four digits it picked, and their weights
after joining both directions.

The scoreboard measures your map with UMAP's **cross-entropy** between the graph and the map. On the map, two digits at
distance d count as similar by q = 1 / (1 + a d^(2b)). An edge costs a lot if its two digits are far apart (q small, but
the weight w is high), and a pair without an edge costs a lot if its digits sit on top of each other (q close to 1 but w
= 0). Distances on the map have no unit of their own, so every map is scored at its best size: the score depends on the
layout, not on how far you spread it. `min_dist` shapes the curve q: how close two digits may get before they count as
fully similar.

<Simulation />

The random start scores about 102. Sorting the digits into three groups by their label helps less than you might
think, to about 87: 17 of the 63 edges join different digits, and they pull the groups towards each other in particular
places. To come close to UMAP, follow the edges, not the labels.

Switch to **Algorithm**. umap-learn stretches the start to 0–10 on both axes, then runs 500 **epochs** of stochastic
gradient descent:

- Every edge pulls its two digits together, but not in every epoch: the strongest edges are pulled once per epoch, an
  edge with half the weight once every two epochs, and so on. Over the run, each edge is pulled in proportion to its
  weight.
- Every pull comes with 5 **pushes** of the first digit away from digits drawn at random. That is how UMAP keeps
  untied digits apart without looking at every pair: pairs without an edge get pushed only now and then, at random.
- The step size falls from 1 to 0 over the run, so the map settles down at the end.

The cross-entropy curve is noisy, because the pushes are random. A run from your map tends to keep your groups where
you put them; from a random start, every run ends with the groups in other places. The scoreboard keeps the best of 5 random
runs, about 28 for the settings you start with.

UMAP's groups end up as tight clumps, far apart. Spread each group to three times its width, so that the digits no
longer overlap, and the score rises to about 39: the cross-entropy rewards tight packing, and `min_dist` sets how
tight.

**Can you beat UMAP?** On this score, a little, if you nudge long enough. A map tuned directly on the cross-entropy
reaches about 21, and it looks almost the same as UMAP's map: the same groups, the same edges, slightly better spacing.
UMAP does not compute this score at all. It only pulls along edges and pushes from a few random digits, and with a
falling step size and random pushes it lands close to the minimum, not on it. What it gains is speed: its work grows
with the number of edges, not with the number of pairs.

<TryThis>

- Untangle the graph by hand. Start with the long, thick edges: which digits do they join?
- Click a digit in the middle of a group and one at its edge. Compare ρ, σ and the weights of their four neighbours.
- Set `n_neighbors` to 3 and then to 10. How many edges are there, and how many join different digits? Which setting
  is easier to untangle?
- Find a digit with more than four edges. Which digits picked it, although it did not pick them?
- In **Algorithm** mode, press **Random start** a few times. Do the groups always end up in the same places? Do the
  edges between groups always end up at the same spots?
- Change `min_dist` from 0 to 0.5 and run again. What happens to the groups?

</TryThis>

---

## All 600 digits: UMAP next to t-SNE

Both maps below start from the PCA map and run at the same time: t-SNE with perplexity 30, UMAP with the
`n_neighbors` and `min_dist` you choose. Press **Run both**.

<UmapCompare />

- **The groups are the same.** Both maps separate the ten digits, and both put 4, 7 and 9 close together. UMAP packs
  each group tighter and leaves more empty space between them.
- **Nearest neighbours:** with `n_neighbors` 15, the nearest neighbour on the UMAP map shows the same digit for about
  78 % of the digits, on the t-SNE map for 85 %, in the pixels for 85.8 %. With 5 neighbours UMAP reaches about 82 %,
  with 50 only about 73 %: more neighbours make the map coarser, like a higher perplexity. umap-learn lands at the same
  values; single runs differ by a percentage point or two.
- **`min_dist`** changes how tight the groups are, not which ones form. With 0 the digits pile up into dense clumps,
  with 0.5 they spread out and the agreement falls to about 70 %.
- **Speed:** with 600 digits, UMAP's optimisation is already a few times faster here, but both finish within seconds.
  The real difference comes with large data: UMAP's work per epoch grows with the edges of its graph, exact t-SNE's
  with all pairs. With approximate neighbours, umap-learn maps millions of points.
- **New points:** umap-learn has a `transform` that places new data on an existing map; scikit-learn's TSNE has none.
- **The warnings for t-SNE maps also hold for UMAP:** group sizes and the distances between groups are not reliable.
  Much of the coarse layout comes from the start, and both maps here start from PCA.

<TryThis>

- Run with `n_neighbors` 5, 15 and 50. Which digits merge first as the number of neighbours grows?
- Set `min_dist` to 0 and then to 0.5. Does the agreement change much? Do the groups change, or only their size?
- Compare where the 3s, 5s and 8s lie on both maps. Which pairs of digits touch on both?

</TryThis>

---

## The key formulas

The weight of the edge from digit i to its neighbour j. ρ_i is the distance to the nearest neighbour, and σ_i is chosen
so that the weights of the k − 1 other neighbours add up to log₂ k:

<Formula tex={String.raw`w_{j\mid i} = \exp\!\left(-\frac{d_{ij} - \rho_i}{\sigma_i}\right), \qquad \sum_{j} w_{j\mid i} = \log_2 k`} />

Joining both directions (the fuzzy union), and the similarity of two points on the map, whose a and b come from
`min_dist`:

<Formula tex={String.raw`w_{ij} = w_{j\mid i} + w_{i\mid j} - w_{j\mid i}\, w_{i\mid j}, \qquad q_{ij} = \frac{1}{1 + a \lVert y_i - y_j\rVert^{2b}}`} />

The cross-entropy between the graph and the map, over all pairs. The first term pulls tied points together, the second
pushes untied ones apart:

<Formula tex={String.raw`\mathrm{CE} = \sum_{i < j} w_{ij} \log\frac{w_{ij}}{q_{ij}} + \left(1 - w_{ij}\right) \log\frac{1 - w_{ij}}{1 - q_{ij}}`} />

**Takeaway:** UMAP turns the data into a graph of nearest neighbours and then lays out the graph. You can do the second
step by hand for 24 digits by untangling the edges; UMAP does it with pulls along edges and pushes from random points,
which is why it scales to large data. Trust its neighbourhoods and groups, not the sizes or the gaps between them.

<MnistCredit />
