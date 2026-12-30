<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Every clustering method carries its own idea of what a group is. K-Means looks for round groups around a centre.
DBSCAN looks for dense regions separated by empty ground. Hierarchical clustering joins whatever is closest, a Gaussian
mixture fits tilted bells, mean shift climbs to density peaks, spectral clustering follows chains of neighbours and
BIRCH first squeezes the points into small round summaries, then groups those. On
three round blobs they all agree. On a smiley, two moons or a ring around a ring they don't, and that is the
quickest way to understand them.

Pick a shape below. Its colours show the parts it was built from: the face, the eyes and the mouth of the smiley, for
example. The models never see these colours. Add noise if you like: random points spread over the whole square.

<Simulation />

**Compare all** runs the seven models on the same points with the settings shown, and colours each picture by the
clusters that model found. The score under each picture is the **adjusted Rand index** against the parts of the shape:
1 means the model found exactly the parts, 0 means its grouping agrees no better than chance. Added noise counts as one
more part, so a model that sets the noise aside as noise is rewarded, and one that forces it into the clusters loses
points. Uniform points and your own drawing have no parts, so the score there is the silhouette.

Click a picture to open that model. In **You** mode you do its job by hand:

- **K-Means:** click to place centres, and every point joins its nearest centre.
- **DBSCAN:** click a point to start a cluster there and watch it spread through the dense neighbourhood.
- **Hierarchical:** drag the cut through the tree of merges.
- **Gaussian mixture:** click to place bells.
- **Mean shift:** drop windows and watch them climb.
- **Spectral:** set the centres in the embedding, the second picture.
- **BIRCH:** do its global step: paint the summaries into groups.

In **Algorithm** mode the model runs, step by step where there are steps, and starts from your choice where that makes
sense. The scoreboard compares your result with the algorithm's.

<TryThis>

- Start with **Blobs**, then raise the spread step by step. Which models lose the three blobs first, and which ones only once the blobs really overlap?
- On the **Smiley**, which models find face, eyes and mouth? Open K-Means and place four centres by hand. Can any placement give the face, the eyes and the mouth their own cluster, and why not?
- Add 20 % noise to the smiley. Which model gains from the extra part "noise", and what happens to the others?
- On **Two moons** and **Rings**, compare single and Ward linkage in the hierarchical model. Why does single linkage follow the chain of points?
- Open **Spectral** on the rings and look at the embedding. Where do the two rings end up? Then lower the neighbours per point until the graph falls apart into more pieces.
- **Density bars:** find an ε for DBSCAN that keeps the dense middle bar and the two sparse ones as clusters. Is there one?
- **Mean shift** on blobs: make the bandwidth small, then large. How does the number of peaks change, and does it ever match the number of blobs without you telling it?
- **BIRCH** on **Two moons**: with T = 0.5 the summaries are small, yet Ward's global step cuts the moons badly. Open BIRCH and paint the summaries yourself. Can you get both moons? Then raise T until even your painting can no longer separate them.
- **Uniform** points have no groups at all. What do the models find anyway?
- **Draw your own:** draw something that K-Means gets right and DBSCAN gets wrong, then the opposite.

</TryThis>

---

## Two new models

**Mean shift** puts a window of radius h (the **bandwidth**) on every point. Each window moves to the mean of the points
inside it:

<Formula tex={String.raw`m \leftarrow \frac{1}{|N(m)|} \sum_{x_i \in N(m)} x_i, \qquad N(m) = \{\, x_i : \lVert x_i - m \rVert \le h \,\}`} />

The mean of the points in a window lies towards the denser side, so every window climbs uphill until it stops on a
peak of the point density. Windows that end on the same peak form one cluster. The number of clusters is the number of
peaks, so you choose the bandwidth instead of k.

**Spectral clustering** first builds a graph: every point is linked to its nearest neighbours, with weights collected in
the matrix A and the number of links per point on the diagonal of D. The eigenvectors of the normalised graph Laplacian
that belong to its smallest eigenvalues give every point new coordinates:

<Formula tex={String.raw`L = I - D^{-1/2} A\, D^{-1/2}`} />

In those coordinates, points that are connected through the graph sit close together, even if they lie far apart on a
ring. K-Means in the new coordinates then separates what was impossible to separate with centres in the original plane.
If the graph falls apart into several pieces, L has one eigenvalue 0 for each piece.

**Takeaway:** There is no best clustering method, only one that suits the shape of your groups. K-Means and Gaussian
mixtures want compact groups. DBSCAN and mean shift want density with gaps in between. Single linkage and spectral
clustering want connected chains. Look at the data first, then pick the model whose idea of a group fits.
