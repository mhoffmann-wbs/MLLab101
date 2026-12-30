<script>
	import Simulation from './Simulation.svelte';
	import TopDown from './TopDown.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Twelve villages lie scattered over a map, and you want to sort them into groups of neighbours. You do not know how many
groups there are. **Hierarchical clustering** does not ask: it starts with every village as its own group and keeps
joining the two closest groups until only one is left. The history of those joins is a tree, the **dendrogram**. Cutting
the tree at some height gives you clusters.

One question remains: how far apart are two _groups_? Between two villages it is the distance on the map, but between
groups you need a rule, the **linkage**. Single linkage takes the closest pair of villages, complete linkage the
farthest pair, average linkage the mean over all pairs, and Ward linkage the merge that adds the least spread inside
the groups.

In the **You** mode, click a village and then another one to merge their groups. After every merge you are told whether
you took the closest pair under the current linkage, and the tree on the right records your merges. The second example,
**Three settlements**, has 40 houses: there the algorithm builds the tree, and you choose the linkage and the cut.

<Simulation />

Then switch to **Algorithm**. It runs the same procedure merge by merge and grows the dendrogram. Once all villages are
joined, drag the dashed line to cut the tree: the villages below the cut are coloured by the cluster they belong to.
Change the linkage and watch the tree, and with it the clusters, change shape.

---

## Forty houses, four linkages

In the example **Three settlements**, 40 houses lie in three settlements you can tell apart at a glance: a village of 14
houses strung along a river in the north, 8.5 km from end to end, a round town of 16 houses in the south-west, and a
hamlet of 8 in the south-east. Two lone farms belong to the town and to the hamlet. Thirty-nine merges are too many to
click, so in **You** you pick the linkage and drag the cut, and the scoreboard tells you how well your clusters match the
settlements (adjusted Rand index, 1 = exactly the settlements). **Algorithm** grows all four trees side by side and cuts
each into the same number of clusters. At three clusters:

- **Single linkage** keeps the river village whole, because no gap along the river is wider than 0.92 km. But the town
  and the hamlet are only 2.41 km apart at their closest houses, and the farms are 2.62 and 2.96 km from their nearest
  neighbour. So town and hamlet merge first, and the last two clusters besides the river are a farm and everything else
  (agreement 0.63). No cut of the single-linkage tree gives the three settlements.
- **Complete linkage** judges a group by its farthest pair, and the river village is 8.5 km long. It is cheaper to join
  the western half of the river to the town and the eastern half to the hamlet (agreement 0.68).
- **Average linkage** and **Ward linkage** find the three settlements (agreement 1). Ward still pays for the long
  river: cut one level lower, and the river is the first cluster to be split in two.

So the linkage is a modelling choice: single linkage follows chains but lets them leak across narrow gaps, complete and
Ward prefer compact, round groups and cut long ones, and average sits in between. Look at the shapes in your data before
you choose.

<TryThis>

- In **You**, merge all twelve villages without a single wrong pick under average linkage. Then switch to single linkage: do your merges still count as closest pairs?
- Compare where village L joins under single and under complete linkage. Why does it join much later with complete linkage?
- In **Algorithm**, find a cut height that gives exactly three clusters, then one that gives four. How much room do you have to move the line before the clusters change?
- Look at the clusters under single linkage. Can you see a chain of villages being pulled together one by one? Why does the closest pair allow that?
- You never chose the number of clusters before running the algorithm. Where in the tree would you look to decide how many there are?
- In **Three settlements**, try every linkage in **You**. With which ones can you reach an agreement of 1, and how much room does the cut have there?
- In **Algorithm**, cut all four trees into four and then five clusters. Which linkage now does best, and what do its extra clusters contain?

</TryThis>

---

## Top down: splitting instead of merging

So far the tree grew from the bottom: single houses were merged into ever larger groups (**agglomerative** clustering).
You can also grow it from the top. Start with all 40 houses in one group and split a group in two, again and again:
this is **divisive** clustering. Its best-known form is **bisecting K-Means**. It always splits the group with the
largest spread, and it splits with 2-means, so that the two halves keep as little spread as possible. The spread of a
group is the sum of the squared distances of its houses to its centre, the same quantity that Ward linkage keeps small.

In **You**, you do the splitting: drag a cutting line into a group and press Split. The line splits the group it reaches
into, along its extension, so the two halves lie on either side of it. The scoreboard compares the spread left in your
groups with the spread bisecting K-Means has left after the same number of splits. In the tree, every
group not split yet is a block, as tall as its spread and as wide as its number of houses. In **Algorithm**, bisecting
K-Means always splits the tallest block. Once it has run, choose the number of groups and compare it with a linkage,
its tree cut into as many groups. The switch at the top holds a second example, **Two towns and a road**.

<TopDown />

The first split is the surprise. The obvious cut separates the river village from the south, but it only lowers the
spread from 462.18 to 268.95 km², because the 8.5 km long river keeps 101.27 km² for itself. Cutting the map into a
west and an east half lowers it to 250.00 km², so bisecting K-Means cuts the river in two. That split stays: a tree
grown from the top can never put the two halves together again. The next two splits take the western half of the river
off the town and the eastern half off the hamlet. At three groups, bisecting K-Means has 151.45 km² left and agrees
with the settlements at only 0.66. At four, it has the two halves of the river, the town and the hamlet (agreement
0.86).

You can do better. Cut off the river first, then split the south into town and hamlet: these are exactly the three
settlements, with 138.83 km² left. That is less than bisecting K-Means has at three groups, although the smallest
spread is exactly what it aims for. Each of its splits is the best split of one group, but the best first split is not
the best start for three groups. Both directions are greedy: bottom-up never undoes a merge, top-down never undoes a
split. Plain K-Means, which places all three centres at once, finds the 138.83 km², and so does Ward linkage.

Three groups is the number that matters on this map, and that is exactly where top-down fails, at its very first
decision. Part of the reason is the spread itself: it punishes long groups. Measured by spread, three groups are not
special here (462.18 → 250.00 → 138.83 → 63.62 km² for the best one to four groups). You see three settlements because
a village strung along a river reads as one place. Still, this does not make top-down the worse method in general. At
two groups bisecting K-Means finds the best split there is (250.00 km², Ward 268.95), and at four it leaves less spread
than Ward (65.40 against 69.40 km²). Both directions make greedy decisions they never revisit. Which one pays depends on
where its mistake falls, and here top-down's falls at the top.

The second example, **Two towns and a road**, turns the picture around. Two towns of 16 houses lie 5.6 km apart,
joined by a road with 8 houses, 0.4 km from one to the next. Each road house belongs to the nearer town, so here the
chain is _not_ a group. Bisecting K-Means cuts the road in the middle at its first split: 20 houses on each side,
spread 46.41 km², exactly the two towns. Bottom-up, the road houses are each other's closest neighbours, so every
linkage first joins the road into one group before it reaches either town. Once the road is a group, it can only join
one town as a whole. Complete, average and Ward linkage give all 8 road houses to the eastern town (24 against 16
houses, spread 63.58 km² for complete and Ward, 70.24 km² for average, agreement 0.63). Single linkage chains along the
road from one town to the other and keeps a lone house in the north as its second group (agreement 0). This time the
mistake that cannot be taken back is a merge. At three groups Ward does well again: the two towns and the road between
them, with 27.04 km², less than the 32.21 km² of bisecting K-Means.

Top-down has its own strengths: the very first decision sees all the data, and you can stop after a few splits without
building the rest of the tree. Bottom-up starts with the closest pairs, sees only their neighbourhood, and needs all
39 merges before the top of the tree is known.

scikit-learn's `BisectingKMeans` splits each group with K-Means from random starts. The app tries every straight line
through the group instead, which finds the best split exactly: the two halves of the best 2-means split always lie on
either side of a straight line. With 50 starts per split (`n_init=50`), scikit-learn finds the same splits here.

<TryThis>

- Find the three settlements with two splits. How much less spread do you leave than bisecting K-Means?
- Now make the first split the way bisecting K-Means does, through the middle of the river. Can you still reach the three settlements with later splits?
- In **Algorithm**, watch which block is split next. Is it always the group with the most houses?
- In **Algorithm**, choose 2, 3 and 4 groups and compare bisecting K-Means with Ward. Where does top-down win, and where does it lose?
- In **Two towns and a road**, compare bisecting K-Means with each linkage at two groups. Which ones give the whole road to one town, and why does that happen bottom-up but not top-down?

</TryThis>

---

## The linkage rules

For two groups of points A and B, with d(a, b) the distance between two points, the three simplest rules are:

<Formula tex={String.raw`d_{\text{single}}(A,B)=\min_{a\in A,\,b\in B} d(a,b)`} />

<Formula tex={String.raw`d_{\text{complete}}(A,B)=\max_{a\in A,\,b\in B} d(a,b)`} />

<Formula tex={String.raw`d_{\text{average}}(A,B)=\frac{1}{|A|\,|B|}\sum_{a\in A}\sum_{b\in B} d(a,b)`} />

Ward linkage merges the two groups whose union increases the total within-cluster sum of squares (the squared distance
of every point to its group's centre) the least:

<Formula tex={String.raw`\Delta(A,B)=\frac{|A|\,|B|}{|A|+|B|}\,\lVert \bar a-\bar b\rVert^2`} />

Here ā and b̄ are the centres of A and B. The height of a merge in the dendrogram is the distance at which it happened,
so a tall link means that two far-apart groups had to be joined.

Bisecting K-Means splits a group G into the halves A and B for which the spread drops the most. The drop is the same
expression as Ward's merge cost:

<Formula tex={String.raw`\operatorname{SSE}(G)-\operatorname{SSE}(A)-\operatorname{SSE}(B)=\frac{|A|\,|B|}{|A|+|B|}\,\lVert \bar a-\bar b\rVert^2`} />

Ward merges the pair for which it is smallest, and bisecting K-Means splits where it is largest. In the top-down tree,
the height of a split is the spread of the group it split.

**Takeaway:** hierarchical clustering builds the whole family of clusterings at once, from twelve groups down to one,
and you pick the one you want by cutting the tree. The linkage decides what "close" means for groups: single linkage
chains, complete and Ward linkage form compact groups, and average linkage lies in between. The tree can also grow
from the top, by splitting (divisive clustering, such as bisecting K-Means); that is just as greedy, in the other
direction.
