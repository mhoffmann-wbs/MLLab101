<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Look at a map of GPS fixes from walkers in a park. Your eye finds two curved paths at once, and a few stray fixes
that belong to nobody. What did your eye use? It did not ask "where are two centres?". It saw regions where fixes are
**packed densely**, separated by emptier ground.

**DBSCAN** turns that idea into an algorithm. A cluster is a dense region. It needs no number of clusters in advance, it
follows any shape (a crescent is as good as a blob), and fixes in the empty ground are not forced into any cluster:
they are labelled **noise**. K-Means, in contrast, always cuts the plane into compact pieces around centres, so it
slices a curve in half.

Two numbers define "dense": a radius **ε** and a minimum number of samples **minPts** (the point itself counts). A fix
with at least minPts fixes within ε is a **core point**. A fix with fewer, but within ε of a core point, is a **border
point**: it is on the edge of a cluster. Everything else is noise.

In the **You** mode you are the algorithm's two knobs. Drag the radius and the minimum, and the map is coloured live:
filled shapes are core points, rings are border points, grey crosses are noise, and each cluster has its own colour and
shape. Click a fix (or move between fixes with the arrow keys) to draw its ε circle and see how many fixes it holds. The
scoreboard compares your result with the true grouping (adjusted Rand index) and with K-Means. The default ε is too
small on purpose. The second example, **Different densities**, puts crowded and sparse groups into one park.

<Simulation />

Switch to **Algorithm** and press play. DBSCAN takes the first core point, starts a cluster there, and lets it grow:
every core point inside the circle pulls its own neighbours in, and so on, until no core point has unvisited neighbours
left. Then it looks for the next unvisited core point. Border points join but do not spread any further. Whatever no
cluster reaches stays noise. The **k-distance plot** helps with choosing ε: for each fix it shows the distance to its
minPts-th nearest fix, sorted. Fixes below the ε rule are core points; the knee of the curve is a good first guess.

## Groups of different density

In the example **Different densities**, a crowded playground sits right next to a café terrace, 320 m apart, with 25
fixes each. Further away lies a wide meadow with 40 fixes spread over several hundred metres, and 8 stray fixes. A
single ε has to serve all three groups at once.

At min. samples 5 the best ε is around 0.06 to 0.11 km. Playground and café come out as two clusters, but the meadow is
too sparse for that radius: all of it becomes noise, and the adjusted Rand index stops at 0.85. Raise ε, and from
about 0.17 km the radius bridges the short gap between playground and café, which merge into one cluster, long before
the meadow holds together (most of it from 0.25 km, all of it from 0.37 km, adjusted Rand index 0.72). In between,
the meadow falls apart into fragments. The small chart shows the agreement for
every ε: no setting reaches all three groups.

The way out is to stop choosing one ε. **HDBSCAN** builds the clusters for every ε at once, as a tree, and keeps the
clusters that stay stable over the widest range of radii. A dense group may be stable at a small radius, a sparse one
at a large radius. scikit-learn's `HDBSCAN(min_cluster_size=5)` finds all three groups here, with 9 noise points and an
adjusted Rand index of 0.98 (see the Python code). OPTICS follows the same idea.

<TryThis>

- Find the range of ε where both paths come out whole, with every stray fix as noise. How wide is it, and what is the adjusted Rand index inside it?
- Make ε very small, then very large. What does each extreme do to the number of clusters and to the noise?
- Switch to **Algorithm** and read ε off the knee of the k-distance plot. Then set it there and check the map.
- Raise the minimum number of samples while ε stays put. Which points change from core to border or noise first, and why those?
- Compare with the K-Means bar. Why can no choice of centres follow a curved path?
- In **Different densities**, find the ε where the meadow first holds together as one cluster. What has happened to playground and café by then?
- Still there, change the minimum number of samples and watch the agreement chart. Does any combination of ε and minimum find all three groups?

</TryThis>

## Definitions

The **ε-neighbourhood** of a point p contains every point within distance ε, p itself included:

<Formula tex={String.raw`N_\varepsilon(p) = \{\, q : \lVert p - q \rVert \le \varepsilon \,\}`} />

A point is a **core point** if its neighbourhood is large enough:

<Formula tex={String.raw`\lvert N_\varepsilon(p) \rvert \ge \text{minPts}`} />

A point q is **directly density-reachable** from p if p is a core point and q lies in N<sub>ε</sub>(p). It is
**density-reachable** if a chain of such steps leads from p to q. A cluster is a maximal set of points that are
density-reachable from one core point; a **border point** is in a cluster but is not core, and a point that no core
point reaches is **noise**. Because the chain of steps runs only through core points, a cluster can wind along a
curve.

**Takeaway:** DBSCAN defines clusters by density instead of by centres. You trade the question "how many clusters?"
for "how close is close (ε) and how many make a crowd (minPts)?". In return you get arbitrary shapes and an honest
noise label. Its weak spot is clusters of very different density, where a single ε cannot fit them all.
