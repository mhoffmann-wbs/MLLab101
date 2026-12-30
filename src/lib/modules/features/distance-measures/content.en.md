<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

"Nearest" needs a ruler. As the crow flies, two flats may be close, but a taxi has to follow the streets, and a
removal van may only care about the single largest difference. Nearest neighbours, k-means, DBSCAN and hierarchical
clustering all rank points by some distance, and the choice of that distance decides which points count as close.

Here are the 40 flats again, by size and by distance to the centre, both **standardised** first (as in
[Feature scaling](../feature-scaling/)) and drawn to scale, so that one unit is equally long on both axes. The axes count standard deviations from the average flat: 0 is
average, 1 is one standard deviation above it. Five ways to
measure how far apart two flats are:

- **Euclidean**: the straight line. All points at the same distance form a **circle**.
- **Manhattan**: the sum of the differences per feature, like walking city blocks. Its "circle" is a **diamond**.
- **Chebyshev**: only the largest difference in any one feature counts. Its "circle" is a **square**.
- **Minkowski**: a whole family with a parameter p. p = 1 is Manhattan, p = 2 is Euclidean, and as p grows the shape
  turns into Chebyshev's square.
- **Cosine**: only the direction from the origin counts, not the length. The origin here is the average flat. All
  points within the same angle form a **wedge**.

In the **You** mode one flat is the query, drawn larger than the others. Choose a measure and click the five flats you think are nearest
to it. The dashed line runs through your farthest pick, in the shape of the measure: every flat inside it is at least
as close as that pick, so it should hold exactly your five. The scoreboard adds up the distances to your five picks
and compares the total with the smallest possible total, the five true nearest. "Another query flat" moves to the
next flat where the measures disagree.

<Simulation />

In **Algorithm** mode the shape grows around the query flat until it holds five flats. Under Euclidean distance it
grows as a circle, under Manhattan as a diamond, under Chebyshev as a square. The flats it touches first are not
always the same, and the predicted rent changes with them. The bars show the leave-one-out error of 5-nearest-neighbour
regression under each measure: every flat is predicted from its five nearest among the 39 others. Euclidean,
Manhattan, Chebyshev and Minkowski land within a few euros of each other. Cosine is clearly worse, because a flat a
little bigger and further out than average points in the same direction as one that is much bigger and much further
out, and the two get very different rents.

<TryThis>

- Pick five flats under Euclidean distance, then switch to Manhattan and Chebyshev without changing your picks. Are they still the best five? Which flat is the first to fall out?
- Choose Minkowski and move p slowly from 1 to 10. Watch the shape turn from a diamond into a circle and then towards a square. At which p do the neighbours stop changing?
- Under Chebyshev, find a flat that is close in size but far in distance, and one that is far in both. Which does Chebyshev prefer, and why?
- Switch to cosine and click "Another query flat" a few times. Why do the neighbours of a flat near the middle (+) lie all over the plot?
- In **Algorithm** mode, compare the predicted rent of the same query flat under all five measures.

</TryThis>

---

## The formulas

For two rows a and b with features j = 1 … d, the Minkowski distance of order p ≥ 1 is

<Formula tex={String.raw`d_p(a, b) = \Big(\sum_{j=1}^{d} |a_j - b_j|^p\Big)^{1/p}`} />

p = 1 gives the Manhattan distance, p = 2 the Euclidean distance, and the limit p → ∞ the Chebyshev distance:

<Formula tex={String.raw`d_1 = \sum_j |a_j - b_j| \qquad d_2 = \sqrt{\textstyle\sum_j (a_j - b_j)^2} \qquad d_\infty = \max_j |a_j - b_j|`} />

The cosine distance compares only the angle between the two rows, seen from the origin:

<Formula tex={String.raw`d_{\cos}(a, b) = 1 - \frac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}`} />

It is 0 for the same direction and 2 for opposite directions, whatever the lengths. The same circle, diamond and
square appear in [Ridge & Lasso](../../regression/ridge-lasso/) as the L2 and L1 budgets for the weights.

**Takeaway:** Euclidean distance is the usual default. Manhattan is less dominated by one large difference, and
Chebyshev only by that one. Cosine suits data where only proportions matter and the length does not, such as word
counts of texts or embeddings. In scikit-learn, `KNeighborsClassifier`, `KNeighborsRegressor`, `DBSCAN` and
`AgglomerativeClustering` take a `metric=` argument, and you can tune it like any other hyperparameter. `KMeans` is
tied to Euclidean distance, because the mean is the centre that minimises squared Euclidean distances. Whatever the
measure, scale the features first.
