<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Look at a map of GPS fixes from walkers in a park (the first example, **Two paths**). Your eye finds two curved paths at once, and a few stray fixes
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
scoreboard compares your result with the true grouping (adjusted Rand index) and with K-Means. In **Two paths**, the
default ε is too small on purpose. The second example, **Different densities**, puts crowded and sparse groups into
one park, and the sections below it come back to that example.

<Simulation />

Switch to **Algorithm** and press play. DBSCAN takes the first core point, starts a cluster there, and lets it grow:
every core point inside the circle pulls its own neighbours in, and so on, until no core point has unvisited neighbours
left. Then it looks for the next unvisited core point. Border points join but do not spread any further. Whatever no
cluster reaches stays noise. The **k-distance plot** helps with choosing ε: for each fix it shows the distance to its
minPts-th nearest fix, sorted. Fixes below the ε rule are core points. In **Two paths**, the knee of the curve is a
good first guess.

---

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

---

## OPTICS: one ordering for every ε

The way out is to stop choosing one ε. **OPTICS** was the first answer. Stay in **Different densities**, switch to
**Algorithm**, choose **OPTICS (ordering)** and press play. OPTICS starts at one fix and then always moves on to the unvisited fix that is easiest to
reach from the fixes visited so far. "Easy to reach" is the **reachability distance**: the distance to a visited fix,
but at least that fix's core distance (its k-distance from above). Each step adds one bar to the **reachability
plot**, and on the map a line joins the new fix to the fix it was reached from.

OPTICS stays inside a dense group until the group is used up. So the group becomes a valley of low bars, and the jump
to the next group is a peak. A sparse group, like the meadow, is a shallow, wide valley.

The plot holds the DBSCAN result for every ε. Choose **cut at your ε**: each valley below the dashed line becomes a
cluster, the same as DBSCAN with that ε apart from border points. Move the ε slider to cut at another height without
running anything again. But a cut is still one ε, so it hits the same wall: at best an adjusted Rand index of 0.85.

**Steepness ξ** reads the plot differently. A cluster starts where the bars drop by at least a fraction ξ and ends
where they rise as steeply, so every valley gets its own depth. That is scikit-learn's default,
`OPTICS(min_samples=5, xi=0.05)`. In **Different densities** it finds 7 clusters, with an adjusted Rand index of only 0.17: the meadow has
several shallow sub-valleys, and ξ takes each of them for a cluster. The brackets under the plot show every nested
valley ξ finds. With min. samples 10 and ξ = 0.02, or 9 and ξ = 0.19, it does find all three groups (0.94 and 0.95).
The plot holds the answer, but reading it off takes two well-chosen numbers.

---

## HDBSCAN: every ε at once

**HDBSCAN** also builds the clusters for every ε at once, as a tree, but it decides by itself which clusters to keep:
the ones that stay stable the longest. A dense group may be stable at a small radius, a sparse one at a large radius.

Still in **Different densities**, switch to **Algorithm** and choose **HDBSCAN (every ε)**. Your minimum now has two jobs: it is the minimum number of
samples, and it is also the smallest group that counts as a cluster. HDBSCAN works in four steps.

1. **Core distance.** For every fix, the distance to its minPts-th nearest fix: the k-distance from above. A fix in a
   crowd has a small one.
2. **Mutual reachability.** Two fixes count as close only if both sit in a crowd. Their distance becomes the largest of
   the two core distances and the distance between them, which pushes isolated fixes away from everything.
3. **Every ε at once.** Press play, and ε shrinks from large to small. The grey lines are the edges of the minimum
   spanning tree over these distances that are no longer than ε. Fixes linked by them form a group. When a group falls
   into two parts of at least minPts fixes each, the cluster splits. A smaller part just falls out, as noise. The
   **condensed tree** on the right records all of it: each bar is a cluster, and it narrows as fixes fall out.
4. **Selection.** The last step picks the clusters. A cluster's **stability** adds up how long each of its fixes stays,
   measured in 1/ε. From the bottom up, a cluster is kept if it is more stable than its sub-clusters together.
   In **Different densities**, the meadow beats its fragments, and playground and café together lose to the two of them apart.

In **Different densities** at min. samples 5, HDBSCAN finds all three groups, with 9 noise points and an adjusted Rand index of 0.98. These are the
same labels that scikit-learn's `HDBSCAN(min_cluster_size=5)` gives in the Python code. The dashed line in the tree is
your ε. Roughly speaking, DBSCAN cuts the whole tree at that one height, while HDBSCAN cuts each branch at its own.
Unlike ξ in OPTICS, the stability rule needs no extra number.

<TryThis>

In **Two paths**:

- Find the range of ε where both paths come out whole, with every stray fix as noise. How wide is it, and what is the adjusted Rand index inside it?
- Make ε very small, then very large. What does each extreme do to the number of clusters and to the noise?
- Switch to **Algorithm** and read ε off the knee of the k-distance plot. Then set it there and check the map.
- Raise the minimum number of samples while ε stays put. Which points change from core to border or noise first, and why those?
- Compare with the K-Means bar. Why can no choice of centres follow a curved path?

In **Different densities**:

- Find the ε where the meadow first holds together as one cluster. What has happened to playground and café by then?
- Change the minimum number of samples and watch the agreement chart. Does any combination of ε and minimum find all three groups?
- Switch to **OPTICS** and play the walk. Where in the plot does it move from the playground to the café, and where to the meadow? How do you see each move on the map?
- Choose **cut at your ε** and move the ε slider. Compare with DBSCAN at the same ε: what stays the same, and what differs?
- Choose **steepness ξ** and look for a ξ and a minimum that find all three groups. How wide is the range that works?
- Switch to **HDBSCAN** and step through the sweep. At which ε does the meadow split off from the rest, and at which ε does it fall apart?
- With HDBSCAN on, lower the minimum to 3 and then to 2. Why does it suddenly find many small clusters, and what happens to the tree?

</TryThis>

---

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

For OPTICS and HDBSCAN, the **core distance** core(p) is the distance from p to its minPts-th nearest point, itself
counted. OPTICS' **reachability distance** of q from p is

<Formula tex={String.raw`\operatorname{reach}(q \mid p) = \max\{\operatorname{core}(p),\ \lVert p - q \rVert\}`} />

HDBSCAN uses the symmetric **mutual reachability distance**

<Formula tex={String.raw`d_{\text{mreach}}(p, q) = \max\{\operatorname{core}(p),\ \operatorname{core}(q),\ \lVert p - q \rVert\}`} />

With λ = 1/ε, a cluster C that splits off at λ<sub>birth</sub> has the **stability**

<Formula tex={String.raw`S(C) = \sum_{p \in C} \bigl(\lambda_p - \lambda_{\text{birth}}(C)\bigr)`} />

where λ<sub>p</sub> is the level at which p leaves C, either by falling out or as part of a sub-cluster.

**Takeaway:** DBSCAN defines clusters by density instead of by centres. You trade the question "how many clusters?"
for "how close is close (ε) and how many make a crowd (minPts)?". In return you get arbitrary shapes and an honest
noise label. Its weak spot is clusters of very different density, where a single ε cannot fit them all. OPTICS orders the
points so that the clustering for every ε can be read off one plot. HDBSCAN builds the clusters for every ε as well,
and keeps the most stable ones, each at its own ε.
