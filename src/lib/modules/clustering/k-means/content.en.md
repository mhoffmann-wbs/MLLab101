<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A delivery company serves stops all over town and wants to open a few depots. Nobody has told it which stops belong
together; it has to find the groups itself. That is **clustering**, and **K-Means** is the classic way to do it: pick the
number of depots k, put them somewhere and let every stop belong to its nearest depot. The best placement is the one
where the stops are, in total, as close to their depots as possible.

In the **You** mode, drag the depots. Every stop takes the colour of its nearest depot, and the faint lines show the
distances. **Inertia** is the sum of the squared lengths of those lines. The scoreboard compares yours with the best
placement found. The second example, **Two long streets**, puts the stops along two streets instead of in round
neighbourhoods; the third, **Town and village**, puts a big town next to a small village.

<Simulation />

Now switch to **Algorithm**. It starts from _your_ depots, or from depots on randomly chosen stops if you press
**Random start**, and repeats two steps, which together are **Lloyd's algorithm**: first every stop is assigned to its
nearest depot, then every depot moves to the mean of the stops it just got. Take the steps one at a time with the
**Next** button, or press Play. Both steps can only lower the inertia or keep it, so the algorithm stops when no stop
changes its depot any more. The dashed trails show where each depot has been. You can drag a depot before the first
step or in the middle of a run, and the algorithm continues from where you put it.

That does not mean it finds the _best_ placement. It finds the nearest local optimum, and which one that is depends on
where you started. That is why K-Means is run several times from random starts (k-means++ spreads them out) and the best
result is kept. Press **Best of 10 random k-means++ starts** to see it.

---

## Long, thin groups

In the example **Two long streets**, 50 stops lie along two parallel streets, 8 km long and 2.4 km apart. One route per
street would be the natural split. Put one depot in the middle of each street: every stop then belongs to its own
street (the agreement with the streets, the adjusted Rand index, is 1), but the inertia is at least 233 km². Stops at the ends
of a street are 4 km from their depot.

K-Means only counts squared distances to one centre, so it prefers to cut both streets in half, west against east. That
inertia is 133 km², much lower, and the grouping has nothing to do with the streets (adjusted Rand index about 0). The
algorithm has not made a mistake: it found what it optimises. Round groups of similar size are built into the
objective, and long or unequal groups do not fit it.

A **Gaussian mixture** gives every group its own shape, a long thin ellipse if needed. In Algorithm mode the Gaussian
mixture button fits one from 10 random starts and finds the two streets. Started from the K-Means split, which is
scikit-learn's default, EM stays stuck in that split, so the restarts matter here too.

---

## Groups of different size

In the example **Town and village**, 60 stops are spread over a town about 5 km across and 12 stops sit close together
in a village 3.7 km east of the town's centre. Two depots, one per place, seem obvious. Put each depot at the centre of
its place: the village is served completely, but 6 stops on the town's eastern edge already go to the village depot
(adjusted Rand index 0.65). Every stop goes to the _nearer_ depot, so the border between two depots always runs exactly
halfway between them. Here that is about 1.9 km from each centre: deep inside the town, and far from the village.

Run the algorithm from there and it gets worse: the village depot takes these edge stops, its mean moves west, and it
takes even more. The best fit (153.5 km², down from 163) has the village depot at 6.7 km east instead of 7.4, and it
serves 8 town stops (adjusted Rand index 0.56). For the inertia this is the right answer: the town's far edge is closer
to the village depot than to the town's centre. K-Means has no notion of a "big" or a "tight" group; it only knows centres.

A Gaussian mixture also learns how wide each group is and how many points it has (here 83 % town, 17 % village). A stop
then belongs to the group under which it is most likely, and that border lies close to the tight village. The mixture
button finds both places exactly, in this case even from scikit-learn's K-Means start.

<TryThis>

- With k = 3, put two depots in the southern neighbourhood and one in the middle between the two northern ones, then run the algorithm. Does it end up with one depot per neighbourhood? Compare its inertia with the best fit.
- Press "Best of 10 random k-means++ starts" a few times and also with a different k. Is the restart result ever worse than the best fit on the scoreboard?
- Step through with **Next** and watch the inertia after each step. Why can neither step make it larger?
- Press **Random start** several times and run each to the end. How often does it end with one depot per neighbourhood? Halfway through a bad run, drag one depot into the empty neighbourhood: does the algorithm keep it there?
- Look at the elbow chart while you change k from 2 to 5. Where does adding a depot stop paying off, and what does the silhouette say there?
- Set k = 5. Which depots end up sharing one real neighbourhood, and is the result any more useful?
- In **Two long streets**, put one depot in the middle of each street. Compare the inertia and the agreement with the streets with the best fit. Then run the algorithm from there: does it move?
- Still on the streets, press "Best of 10 random k-means++ starts" and then the Gaussian mixture. Which one finds the streets, and why can the mixture do it?
- In **Town and village**, put one depot in the middle of the town and one in the middle of the village. How many town stops already go to the village depot? Then run the algorithm from there: which way does the village depot move?
- Still in town and village, can you place the two depots so that no town stop goes to the village depot? What does that cost in inertia, and what does the Gaussian mixture do instead?

</TryThis>

---

## The objective and the two steps

K-Means looks for k centres μ₁ … μₖ that minimise the inertia, the within-cluster sum of squares:

<Formula tex={String.raw`J = \sum_{i=1}^{n} \min_{j}\, \lVert x_i - \mu_j \rVert^2`} />

Lloyd's algorithm alternates two steps. With the centres fixed, the best assignment is the nearest centre:

<Formula tex={String.raw`c_i = \arg\min_{j}\, \lVert x_i - \mu_j \rVert^2`} />

With the assignment fixed, the best centre of each cluster C_j is the mean of its points:

<Formula tex={String.raw`\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i`} />

Each step minimises J over one set of unknowns while the other is held fixed, so J never grows. Because the number of
possible assignments is finite, the loop ends, though only at a local minimum. Distances are plain Euclidean, so
K-Means prefers round groups of similar size, and you must choose k yourself: the elbow of the inertia curve and the
silhouette are two hints, not answers.

**Takeaway:** K-Means alternates "assign each point to its nearest centre" and "move each centre to the mean of its
points" until nothing changes. It always settles, but not always on the best solution, so run it from several starts
and keep the lowest inertia.
