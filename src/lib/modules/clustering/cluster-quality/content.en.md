<script>
	import Simulation from './Simulation.svelte';
	import ExternalScores from './ExternalScores.svelte';
	import GapStatistic from './GapStatistic.svelte';
	import ScoresAcross from './ScoresAcross.svelte';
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

In the **You** mode, the colours are _your_ grouping. It starts as the groups the points were drawn from, but you
decide. With **Paint groups**, pick a colour and click points or drag across them to put them into that group. **Clusters**
(1 to 10) sets how many colours there are; when you remove one, its points join the nearest remaining group. With
**Move points** you change the data instead: drag single points, or drag the ringed centre of a group to move the
whole group at once. Click a point to see how its silhouette is made: the solid lines go to its own group (their mean
length is a), the dashed ones to the nearest other group (b). In the silhouette diagram below the map, every point is
one bar, sorted within its group; the dashed line is the mean. The scoreboards compare your grouping with K-Means for
the same number of clusters. The small charts at the bottom show each score for K-Means at k = 1 … 10, and your
grouping as a green diamond at the number of groups it really uses (an empty colour does not count).

Above the map you choose which **score** to show: all four, or one of them. Each one draws what it measures. Inertia
draws a line from every point to its group centre. Silhouette draws the lines of the point you clicked.
Calinski–Harabasz adds the overall mean (black square) and a line from every group centre to it, thicker for bigger
groups. Davies–Bouldin draws each group's spread σ as a dashed circle, and a dashed line to the group it is worst
separated from. Below the map, the selected score is taken apart into its numbers.

<Simulation />

Switch to **Algorithm** to let K-Means group the points, with as many clusters as **Clusters** says; the same slider
sets your colours in the You mode. The small charts mark the k each score prefers. Drag points and watch whether the preferred k moves.

---

## Where they agree, where they don't

**Clear groups.** Three round groups far apart: your grouping is also the one K-Means finds, the silhouette is 0.75,
and all four scores in Algorithm mode point to k = 3. Now pick **Move points** and
drag one point from the north-west group into the middle of the southern one. Its bar turns strongly negative
(−0.84): it is much closer to another group than to its own. The mean drops only from 0.75 to 0.68, but the inertia almost doubles, from 30 to 54 km², because one long distance
counts squared. Switch to **Paint groups** and paint it in the southern group's colour: the bar jumps back to a high
positive value.

**Close together.** Two groups touch. With **Move points**, drag the centre of the eastern group 2 km further east. The inertia does not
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
inertia curve bends twice, at 2 and at 4. Set **Clusters** to 2 and paint one colour per pair: you get the same
grouping as K-Means with k = 2, and your green diamonds move onto its curves at k = 2. Both answers are reasonable: the data has structure at two scales, and the
scores only disagree on which scale is the "right" one. That is your decision, not theirs.

**Two moons.** The two moons are the natural grouping, but every score prefers K-Means' straight cut: silhouette 0.48
instead of 0.29, lower inertia, a better Calinski–Harabasz and Davies–Bouldin. All four scores reward round, compact,
well separated groups. On long, curved or nested shapes they favour the wrong answer, so they are only useful for the
kind of clusters they were built for.

**Units.** Switch the unit from km to m. The picture stays the same, but the inertia grows by a factor of a million.
The silhouette, Calinski–Harabasz and Davies–Bouldin are ratios of distances and do not change. Inertia can only
compare groupings of the same data in the same units, never two datasets.

---

## Can you beat K-Means?

K-Means looks for the grouping with the lowest inertia, and for nothing else. So on inertia you can at best tie with
it, never win. The same holds for Calinski–Harabasz: B + W is the total spread of the data, which no grouping changes,
so for a fixed number of groups CH is high exactly when the inertia is low. The silhouette and Davies–Bouldin measure
something else, and on them you can sometimes beat K-Means by hand.

- **Clear groups, 4 groups:** K-Means cuts 4 points off the north-eastern group. Set **Clusters** to 4 and paint only
  the top point of that group (at 10 km north) in the new colour. Your inertia is almost the same (23.7 against
  23.6 km²), but your silhouette is 0.69 against 0.62, and your Davies–Bouldin is 0.30 against 0.61, better even than
  the 0.33 of the three true groups.
- **Two moons, 2 groups:** paint the 6 points east of 8 km in one colour and all others in the other. Davies–Bouldin
  falls to 0.60, below K-Means' 0.78, although the grouping is clearly worse: silhouette 0.33 instead of 0.48, inertia
  194 instead of 108 km².

Both wins use a tiny group. K-Means' fourth cluster cuts a round group into two halves that sit close together, so
both halves get low silhouettes; a single point costs only that point (its silhouette is 0) and leaves the rest
intact. Davies–Bouldin rates each group by its spread σ, and a small tight group has almost none. Beating an algorithm
on a score shows that the score and the algorithm want different things, not that your grouping is better.

<TryThis>

- **Clear groups:** with **Move points**, drag a point to the empty space between two groups. Which value does its silhouette approach?
- **Clear groups:** drag a point into another group, then paint it in that group's colour. Compare the inertia before and after.
- **Close together:** pull the groups apart and push them into each other until they overlap. When does the mean silhouette fall below 0.3? Does the inertia change at any point?
- **One far point:** drag the far point back to its group. How much does the inertia fall, how much does the silhouette rise?
- **Groups of groups:** in Algorithm mode, drag the two groups of one pair apart until the silhouette chart prefers a different k.
- **Two moons:** paint the moons into a straight cut like K-Means'. Do the scores improve?
- **Clear groups:** set **Clusters** to 4 and find a grouping that beats K-Means on the silhouette. Then try the same on **One far point** with 3 groups.
- Set **Clusters** to 1. Which scores are left, and where is your diamond?
- In any preset, switch to Algorithm and set k one above the "true" number. Which score punishes the extra cluster most clearly?

</TryThis>

---

## How many clusters? The gap statistic

The silhouette, Calinski–Harabasz and Davies–Bouldin need at least two clusters, so they can never answer "there
are no groups here". Inertia exists for k = 1, but it always falls as k grows, also on data without any groups. The
**gap statistic** turns this into a comparison: how much faster does the inertia fall on _your_ data than on random
data in the same place?

- Draw **reference sets**: as many points as the data, uniform in the box that holds the data. They have no groups
  by construction.
- Run K-Means for k = 1 … 6 on the data and on every reference set, and take the logarithm of the inertia, log W.
- The **gap** at k is the mean log W of the reference sets minus log W of the data. A large gap means your clusters
  are much tighter than random data would allow.
- Pick the **smallest** k whose gap is not clearly beaten by the next one: Gap(k) ≥ Gap(k + 1) − s(k + 1), where s
  is the spread of log W across the reference sets.

On the left you see the data, on the right one of the 20 reference sets, both clustered with the same k. In the
**You** mode, drag points and choose k; the dashed box is where the reference points are drawn. In **Algorithm**
mode, the rule is checked step by step, from k = 1 up, until it stops.

<GapStatistic />

- **One cloud:** there are no groups, and the gap falls from k = 1 on (0.25, 0.16, 0.14, …). The rule stops at once:
  k = 1. The silhouette knows no k = 1; its best value is 0.40 at k = 3, a number that looks like weak groups that
  are not there.
- **Clear groups:** the gap jumps from −0.02 at k = 2 to 1.26 at k = 3, and k = 3 is clearly the largest. Yet the
  rule picks k = 1: with three groups in a triangle, splitting them in two helps no more than it helps random points,
  so Gap(1) ≥ Gap(2) − s(2), and the rule stops before it ever sees k = 3. Taking the smallest k makes the gap
  statistic cautious, and sometimes too cautious.
- **Groups of groups:** the rule picks the two pairs (k = 2), the largest gap is at k = 4. Like the other scores, it
  sees both scales; the rule just prefers the coarser one.
- **One far point:** k = 3. The far point gets a cluster of its own, as with every other score.
- **Two moons:** all gaps stay small (below 0.3) and the rule says k = 1. Uniform reference data in a box is a poor
  model for two curved bands: for the gap statistic they are not clearly tighter than random points.

<TryThis>

- **One cloud:** drag a dozen points into a tight group in one corner. From when on does the rule leave k = 1?
- **Clear groups:** look at the log W chart. Where is the gap between the solid and the dashed line largest, and why is the step from k = 1 to 2 so small?
- **Close together:** drag the two groups into each other until the rule picks k = 1.
- **Any example:** click through the reference sets. How much does log W vary between them, and how does this spread show up as error bars?

</TryThis>

With W_k the inertia of the best K-Means fit with k clusters, W*_kb that of reference set b, and B reference sets:

<Formula tex={String.raw`\text{Gap}(k) = \frac{1}{B}\sum_{b=1}^{B} \log W^*_{kb} - \log W_k, \qquad s_k = \text{sd}_b\!\left(\log W^*_{kb}\right)\sqrt{1 + 1/B}`} />

<Formula tex={String.raw`\hat k = \min\{\,k : \text{Gap}(k) \ge \text{Gap}(k+1) - s_{k+1}\,\}`} />

scikit-learn has no function for the gap statistic, but it takes a few lines with `KMeans` (see the Python code).
The reference box can also be aligned with the principal components of the data, which helps with tilted, elongated
clusters.

---

## Scoring against known groups

Sometimes you do know the true groups, at least for part of the data: a labelled sample, a benchmark, or data you built
yourself. Then an **external** score can compare a grouping with them directly. Counting "right answers" does not work,
because cluster numbers mean nothing: calling the clusters 1, 2, 3 or 3, 1, 2 is the same grouping. External scores
therefore look at what both groupings say about the same points.

- The **Rand index** looks at every pair of points: do both groupings agree on whether the two belong together? It is
  the share of pairs on which they agree.
- The **adjusted Rand index** (ARI) subtracts what random labels would reach and rescales: 1 for the same grouping,
  about 0 for chance, negative for worse than chance.
- **Normalised mutual information** (NMI) asks how much knowing a point's cluster tells you about its true group, from
  0 (nothing) to 1 (everything). It is the mean of two halves: **homogeneity** (each cluster holds only one true group)
  and **completeness** (each true group sits in a single cluster).
- **Adjusted mutual information** (AMI) does for the NMI what the ARI does for the Rand index: it subtracts the mutual
  information that random labels with the same cluster sizes would share with the true groups, so chance scores
  about 0.

Below, 36 points come from three groups A, B and C; A and B touch. The shape of a point is its true group, the colour
its cluster. In the **You** mode, click points to move them to another cluster, or start from a preset. In
**Algorithm** mode, K-Means groups them for k = 2 to 5. The table shows how the true groups are spread over the
clusters.

<ExternalScores />

- **True groups:** every score is 1.
- **K-Means, k = 3:** three points of B end up with A. ARI 0.77, NMI 0.82, AMI 0.81. It is a good grouping, but not the true one,
  and only an external score can tell you that.
- **Merge A and B:** completeness stays 1 (no group is cut), homogeneity falls to 0.58 (one cluster holds two groups).
  ARI 0.56, NMI 0.73.
- **Split C:** the opposite. Homogeneity stays 1, completeness falls to 0.83. ARI 0.86, NMI 0.90. Splitting a group
  costs less than merging two, because fewer pairs are affected.
- **Random labels** with three clusters reach a Rand index of about 0.56 and an NMI of about 0.06, though they know
  nothing about the groups. The chart shows that both grow with the number of random clusters (with 12: 0.65 and
  0.21). Only the ARI and the AMI (dashed) stay at 0. Use the adjusted scores when you compare groupings with
  different numbers of clusters.

<TryThis>

- Press **Merge A and B** and then **Split C**. Which of homogeneity and completeness falls each time, and why?
- From the true groups, click one point of A until it has a colour of its own (a cluster with one point). Which score barely notices, which one does?
- Press **Random labels** a few times. How far do the Rand index and NMI stay from 0, and the ARI and AMI?
- In **Algorithm** mode, go from k = 3 to k = 5. How do homogeneity and completeness change?
- Try to beat K-Means' ARI of 0.77 by hand without just copying the true groups: fix only the points where A and B touch.

</TryThis>

With n_ij points in true group i and cluster j, row sums a_i and column sums b_j, and n points in total, the ARI
compares the pairs that both groupings put together with what chance would give:

<Formula tex={String.raw`\text{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - E}{\tfrac12\left[\sum_i\binom{a_i}{2} + \sum_j\binom{b_j}{2}\right] - E}, \qquad E = \frac{\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}}{\binom{n}{2}}`} />

NMI divides the mutual information I(Y; C) of the true groups Y and the clusters C by the mean of their entropies:

<Formula tex={String.raw`\text{NMI} = \frac{I(Y; C)}{\tfrac12\left[H(Y) + H(C)\right]}, \qquad h = \frac{I(Y; C)}{H(Y)}, \quad c = \frac{I(Y; C)}{H(C)}`} />

The AMI subtracts E[I], the mutual information expected for random groupings with the same group and cluster sizes:

<Formula tex={String.raw`\text{AMI} = \frac{I(Y; C) - E[I]}{\tfrac12\left[H(Y) + H(C)\right] - E[I]}`} />

---

## Other algorithms, same scores

So far every grouping came from K-Means or from you. The internal scores accept any labels, so you can also use them
to compare algorithms: Ward and single linkage from hierarchical clustering (cut into k clusters), and DBSCAN. DBSCAN
brings a problem of its own: its **noise points** (label −1) belong to no cluster. There are three ways to score them,
and each gives a different number:

- **Leave them out:** score only the points DBSCAN kept. The hardest points are gone, so the score rises.
- **As one cluster:** keep −1 as one more cluster. This is what happens if you pass DBSCAN's labels to
  `silhouette_score` as they are. Scattered noise points make a very loose "cluster", so the score falls.
- **Each alone:** every noise point is a cluster of its own, with silhouette 0.

In the **You** mode, pick a method and its settings; noise points are grey crosses. The scoreboard compares the
silhouette with that of the true groups, and the last row shows the adjusted Rand index against them, which the
internal scores never see. In **Algorithm** mode, every method is tuned for the best silhouette over a grid of
settings.

<ScoresAcross />

- **Clear groups:** K-Means, Ward and single linkage all find the three groups (silhouette 0.75, ARI 1). DBSCAN with
  eps 0.7 and `min_samples` 5 declares 14 of the 36 points noise. Leave them out and the silhouette is 0.85, _better_
  than the true groups; count them as a cluster and it is 0.25. Same clustering, three very different scores.
- **Tuned for the silhouette, noise left out,** DBSCAN always takes the smallest eps: two tiny, dense clusters, more
  than 80 % noise, silhouette above 0.9, ARI close to 0. Leaving the noise out rewards throwing points away. Cap the
  noise (here at 10 %) or report the noise share next to the score.
- **Two moons:** single linkage and DBSCAN with eps 0.9 find the two moons exactly (ARI 1). Their silhouette is only
  0.29, while K-Means' straight cut gets 0.48 with an ARI of 0.26. Tuned for the silhouette, every method moves away
  from the moons. The internal scores cannot judge methods made for shapes they do not reward.

<TryThis>

- **Clear groups, DBSCAN:** set eps to 0.7 and `min_samples` to 5, then switch between the three ways to score the noise. Which one would you report?
- **One far point, DBSCAN:** with eps 0.9 and `min_samples` 3, the far point is the only noise point. Which noise handling changes the score most, and why so little?
- **Two moons:** compare single linkage and Ward with k = 2. Which one finds the moons, and which one has the higher silhouette?
- In **Algorithm** mode, compare the rows "noise left out" and "≤ 10 % noise" on every example.

</TryThis>

---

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

All four are **internal** scores: they use only the points. When you know the true groups, use an **external**
score instead (see the section above). In scikit-learn, the internal scores are `silhouette_score`, `silhouette_samples`,
`calinski_harabasz_score` and `davies_bouldin_score` in `sklearn.metrics`, and inertia is `KMeans(...).inertia_`.

**Takeaway:** inertia measures only how tight the groups are, grows with squared distances and units, and always
falls as k grows. K-Means minimises only the inertia (and with it Calinski–Harabasz), so a grouping by hand can beat it
on the silhouette or Davies–Bouldin, often with a tiny group. The silhouette, Calinski–Harabasz and Davies–Bouldin also measure separation and do not depend on
the unit, so they can suggest a k, but they can disagree when the data has structure at several scales, and all of
them prefer round, compact groups. The gap statistic compares the inertia with random data and is the only one that
can answer "no groups" (k = 1), but its rule may stop before the largest gap. Use them as hints, and always look at
the groups themselves.
