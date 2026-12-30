<script>
	import Simulation from './Simulation.svelte';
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

**Takeaway:** hierarchical clustering builds the whole family of clusterings at once, from twelve groups down to one,
and you pick the one you want by cutting the tree. The linkage decides what "close" means for groups: single linkage
chains, complete and Ward linkage form compact groups, and average linkage lies in between.
