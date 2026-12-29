<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

In classification you can count how many answers are right. Clustering has no answers to compare with: nobody told
the algorithm which points belong together. So how do you tell a good grouping from a bad one? You score it with the
points alone. A good grouping has **tight** groups (points close to their own group) that are **well separated** (far
from the other groups). Every internal score measures these two things, but each in its own way, and that is why they
sometimes disagree.

- **Inertia** is the sum of the squared distances of every point to the centre of its group. It only measures
  tightness, in squared units. K-Means minimises it.
- The **silhouette** asks every point: how far am I, on average, from the other points of my group (a), and how far
  from the nearest other group (b)? Its value s = (b − a) / max(a, b) is close to 1 when the point sits deep inside its
  group, 0 when it sits on the border, and negative when it is closer to another group. The silhouette score is the
  mean over all points.

In the **You** mode, the colours are _your_ grouping: the groups the points were drawn from. Drag single points, or
drag the ringed centre of a group to move the whole group at once. Click a point to see how its silhouette is made:
the solid lines go to its own group (their mean length is a), the dashed ones to the nearest other group (b). In the
silhouette diagram below the map, every point is one bar, sorted within its group; the dashed line is the mean. The
scoreboards compare your grouping with K-Means for the same number of groups.

Above the map you choose which **score** to show: all four, or one of them. Each one draws what it measures. Inertia
draws a line from every point to its group centre. Silhouette draws the lines of the point you clicked.
Calinski–Harabasz adds the overall mean (black square) and a line from every group centre to it, thicker for bigger
groups. Davies–Bouldin draws each group's spread σ as a dashed circle, and a dashed line to the group it is worst
separated from. Below the map, the selected score is taken apart into its numbers.

<Simulation />

Switch to **Algorithm** to let K-Means group the points, with as many clusters as you set with k. Below the
diagram, four small charts show each score for the best K-Means fit at k = 1 … 6, with the k each one prefers. Drag
points and watch whether the preferred k moves.

## Where they agree, where they don't

**Clear groups.** Three round groups far apart: your grouping is also the one K-Means finds, the silhouette is 0.75,
and all four scores in Algorithm mode point to k = 3. Now drag one point from the north-west group into the middle of
the southern one. Its bar turns strongly negative (−0.84): it is much closer to another group than to its own. The
mean drops only from 0.75 to 0.68, but the inertia almost doubles, from 30 to 54 km², because one long distance
counts squared. Click it and move it to the southern group: the bar jumps back to a high positive value.

**Close together.** Two groups touch. Drag the centre of the eastern group 2 km further east. The inertia does not
change at all (27.3 km²), because no point moved closer to or further from _its own_ centre. The silhouette rises from
0.50 to 0.72, Calinski–Harabasz triples and Davies–Bouldin falls. Inertia measures only tightness, the other three
also measure separation.

**One far point.** One point in the north-east belongs to the eastern group. On its own it causes 54 % of the
inertia (29 of 53 km²). Remove it and the inertia would be 22 km²; the silhouette would change only from 0.69 to 0.74.
Squared distances make inertia very sensitive to single far points; the silhouette averages over all points and
barely notices. In Algorithm mode with k = 3, K-Means gives the far point a cluster of its own, and every score
likes that: a "cluster" of one point is often an outlier, not a group.

**Groups of groups.** Four groups in two pairs. Your grouping (four groups) has a silhouette of 0.60, but K-Means with
k = 2, one cluster per pair, scores 0.72, and Davies–Bouldin also prefers two. Calinski–Harabasz prefers four, and the
inertia curve bends twice, at 2 and at 4. Both answers are reasonable: the data has structure at two scales, and the
scores only disagree on which scale is the "right" one. That is your decision, not theirs.

**Two moons.** The two moons are the natural grouping, but every score prefers K-Means' straight cut: silhouette 0.48
instead of 0.29, lower inertia, a better Calinski–Harabasz and Davies–Bouldin. All four scores reward round, compact,
well separated groups. On long, curved or nested shapes they favour the wrong answer, so they are only useful for the
kind of clusters they were built for.

**Units.** Switch the unit from km to m. The picture stays the same, but the inertia grows by a factor of a million.
The silhouette, Calinski–Harabasz and Davies–Bouldin are ratios of distances and do not change. Inertia can only
compare groupings of the same data in the same units, never two datasets.

<TryThis>

- **Clear groups:** drag a point to the empty space between two groups. Which value does its silhouette approach?
- **Clear groups:** drag a point into another group, then use the group buttons to move it into that group. Compare the inertia before and after.
- **Close together:** pull the groups apart and push them into each other until they overlap. When does the mean silhouette fall below 0.3? Does the inertia change at any point?
- **One far point:** drag the far point back to its group. How much does the inertia fall, how much does the silhouette rise?
- **Groups of groups:** in Algorithm mode, drag the two groups of one pair apart until the silhouette chart prefers a different k.
- **Two moons:** move a few points of one moon to the other group (click, then the group button) to imitate the K-Means cut. Do the scores improve?
- In any preset, switch to Algorithm and set k one above the "true" number. Which score punishes the extra cluster most clearly?

</TryThis>

## The four scores

Inertia, with μ_c(i) the centre (mean) of the group of point i:

<Formula tex={String.raw`W = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2`} />

Silhouette of point i, with a(i) the mean distance to the other points of its own group and b(i) the mean distance to
the points of the nearest other group. The silhouette score is the mean of s(i), and a point alone in its group gets 0:

<Formula tex={String.raw`s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}`} />

Calinski–Harabasz compares the spread between the group centres (B, each centre weighted by its group size n_j and
measured from the overall mean μ) with the spread within the groups (W, the inertia), for k groups and n points.
Higher is better:

<Formula tex={String.raw`CH = \frac{B / (k - 1)}{W / (n - k)}, \qquad B = \sum_{j=1}^{k} n_j \lVert \mu_j - \mu \rVert^2`} />

Davies–Bouldin looks at each group's worst neighbour: σ_j is the mean distance of the points of group j to its
centre. Lower is better, 0 is the minimum:

<Formula tex={String.raw`DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \frac{\sigma_i + \sigma_j}{\lVert \mu_i - \mu_j \rVert}`} />

All four are **internal** scores: they use only the points. If you do know the true groups for some data, an
**external** score such as the adjusted Rand index compares the grouping with them directly (the K-Means module uses
it for the two streets). In scikit-learn, the internal scores are `silhouette_score`, `silhouette_samples`,
`calinski_harabasz_score` and `davies_bouldin_score` in `sklearn.metrics`, and inertia is `KMeans(...).inertia_`.

**Takeaway:** inertia measures only how tight the groups are, grows with squared distances and units, and always
falls as k grows. The silhouette, Calinski–Harabasz and Davies–Bouldin also measure separation and do not depend on
the unit, so they can suggest a k, but they can disagree when the data has structure at several scales, and all of
them prefer round, compact groups. Use them as hints, and always look at the groups themselves.
