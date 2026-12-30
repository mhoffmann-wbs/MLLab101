<script>
	import Simulation from './Simulation.svelte';
	import Stream from './Stream.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A lightning detection network records every strike as a position on the map, thousands of them in one stormy evening.
You want to find the storm cells, but you cannot keep every strike: the data arrive one after another, and memory is
limited. K-Means passes over all points again and again; hierarchical clustering even needs the distance between every
pair of points. **BIRCH** (Balanced Iterative Reducing and Clustering using Hierarchies) reads every strike once and
keeps only small **summaries**.

A summary of a group of points is its **clustering feature**, three things: the number of points N, their linear sum
LS (the coordinates added up) and their sum of squares SS (the squared lengths added up). That is enough to know the
group's centre, LS / N, and its **radius**, the typical distance of its points from the centre. And two summaries can
be merged by simply adding them, without looking at a single point again.

In the **You** mode the first 40 strikes arrive one at a time; the ringed one is next. Put it into a summary by clicking
the summary's circle, or press **New summary**. One rule: a summary's radius must stay within the threshold **T**, shown
as a dashed circle in the corner of the map. While you point at a summary, a dashed circle shows the radius it would get.
Fewer summaries mean less memory, and the scoreboard compares your count with BIRCH's after the same strikes. **BIRCH's
choice** takes one step by BIRCH's rule; **BIRCH's rule for the rest** finishes the stream.

<Simulation />

BIRCH's rule is simple: put the strike into the **closest** summary if the radius stays within T, otherwise open a new
summary. With T = 0.8 km that gives 9 summaries for the 40 strikes. You can do better. At strike 30, the closest summary
would grow to a radius of 0.83 km, so BIRCH opens a new one; but another summary nearby would take the strike with a
radius of 0.71 km. Use it and you finish with 8. BIRCH only ever tries the closest summary: it gives up a little memory to
stay fast.

Once all strikes are in, the summaries are still only small pieces of the storm cells. The **global step** turns them
into clusters: here Ward linkage, as in [hierarchical clustering](../hierarchical/), joins the summary centres into k
groups, and every strike takes the group of its nearest centre. On the 9 centres, k = 3 gives exactly the three storm
cells (adjusted Rand index 1). Ward has to join only 9 centres instead of 40 strikes, and on a big data set that is the
whole point.

---

## The CF tree

Switch to **Algorithm**. With thousands of summaries, comparing every new strike with all of them would be slow. BIRCH
therefore keeps its summaries in a tree, the **CF tree**. Every node holds at most **B** entries (the branching factor).
In a leaf, an entry is a summary. Further up, an entry is the sum of all the summaries below it, which is again just a
clustering feature, because summaries add up.

A new strike walks down from the root. At every node it picks the entry whose centre is closest, until it reaches a
leaf; there the rule from above applies. If a leaf now has more than B entries, it **splits**: its two entries that are
farthest apart become the seeds of two new leaves, and every other entry goes to the closer seed. The parent gets one
more entry, so it may have to split as well. When the root splits, the tree grows by one level at the top, so all leaves
always stay at the same depth: the tree stays _balanced_, the B in BIRCH.

Step through the 40 strikes with **Next strike** or press Play. The map colours the summaries by their leaf, and the tree
below shows every node as a box with the N of each entry. The path the strike took is outlined. With B = 3 the tree is
three levels high after 40 strikes, with splits at strikes 4, 18 and 30.

The tree is quick, but not exact. At strike 11 the walk down the tree turns into the wrong branch: the closest summary
in the leaf it reaches would grow to 1.82 km, so the strike opens a new summary, although the closest summary of all,
in another leaf, would have taken it with a radius of 0.40 km. With B = 3, BIRCH ends with 10 summaries instead of 9. A
larger B makes this rarer; scikit-learn's default is B = 50, and with it the 40 strikes fit into a single leaf.

<TryThis>

- Sort the 40 strikes yourself with T = 0.8 km. Can you get by with 8 summaries? Watch strike 30.
- Press **BIRCH's rule for the rest** at the start, then **Undo** a few times and choose differently. Does a different
  choice early on change how many summaries you need at the end?
- Set T to 0.5 km and then to 1.2 km. How does the number of summaries change, and what happens to the spread hidden
  inside them?
- In **Algorithm** mode, set B = 2 and step through. How high does the tree grow, and at which strikes does it split?
- With B = 3, step to strike 11 and read what happens there. Then set B = 50 and look at strike 11 again.
- At the end of the stream, set the storm cells to 2 and to 4. Which summaries does Ward put together?

</TryThis>

---

## Two thousand strikes in one pass

Now the whole evening: 2,000 strikes, read in one pass with scikit-learn's default branching factor of 50. With T =
0.8 km, they end up in **22 summaries**: 88 numbers in memory instead of 4,000 coordinates. The summaries hide only 4 % of
the total spread, and the global step finds the three storm cells almost exactly (adjusted Rand index 0.98).

The curve on the right shows how the number of summaries grows while the strikes are read. After 50 strikes there are
10, after 200 there are 16; the 22nd and last summary opens at strike 663, and the remaining 1,337 strikes all
fall into existing ones. Once the storm cells are covered, almost every new
strike falls into an existing summary. Memory no longer grows with the data, only with the area the data cover. Press
Play to watch the stream.

The threshold sets the balance between memory and detail. With T = 0.5 km you get 61 summaries that hide 1.8 % of the
spread; with T = 1.6 km, just 3 summaries, one per storm cell, that hide 16 %. More summaries do not always give a better
global step, though: at T = 1.0 km the agreement with the storm cells drops to 0.86, because Ward sees only the 11
centres and does not know how many strikes each one stands for.

The result also depends on the **order** of the stream. Reversed, the same strikes give 21 summaries. Sorted from west to
east, as if the storm crossed the map, they give only 15, but these hide 1,114 km² of spread instead of 763: each summary
keeps growing eastwards as long as the radius allows, and its centre wanders along. BIRCH never revisits a decision, so
the first strikes shape everything that follows.

<Stream />

<TryThis>

- Press Play and watch the counter. From when on does the number of summaries hardly grow?
- Move T from 0.3 km to 2 km. Find a threshold where the summaries match the storm cells one to one. Does a larger
  threshold always give fewer summaries?
- Compare the three orders at T = 0.8 km. Which gives the fewest summaries, and what does that cost?
- Set T = 1.0 km and look at the global step. Which strikes end up in the wrong storm cell, and why can Ward not tell?

</TryThis>

---

## Key formulas

A summary of the points x₁ … x_N is the clustering feature

<Formula tex={String.raw`CF = (N,\ LS,\ SS) = \Big(N,\ \sum_{i=1}^{N} x_i,\ \sum_{i=1}^{N} \lVert x_i \rVert^2\Big)`} />

Two summaries are merged by adding them, without the points:

<Formula tex={String.raw`CF_1 + CF_2 = (N_1 + N_2,\ LS_1 + LS_2,\ SS_1 + SS_2)`} />

Centre and radius (the root mean square distance of the points from the centre) follow from the three numbers:

<Formula tex={String.raw`c = \frac{LS}{N}, \qquad R = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \lVert x_i - c \rVert^2} = \sqrt{\frac{SS}{N} - \lVert c \rVert^2}`} />

A new point x joins the closest summary if the merged radius stays within the threshold, R(CF + CF(x)) ≤ T; otherwise it
opens a new summary. Each node of the CF tree holds at most B entries.

**Takeaway:** BIRCH reads the data once and keeps only summaries (N, LS, SS) in a balanced tree; memory grows with the
area the data cover, not with their number. The threshold trades memory for detail, the order of the stream changes the
summaries, and a global step such as Ward linkage turns the summaries into the final clusters.
