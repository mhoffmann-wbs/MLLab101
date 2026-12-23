<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A decision tree classifies with a chain of yes/no questions, like "is the seed longer than 8 mm?". Every question cuts the
plane along one axis into two rectangles, and every rectangle ends up with a label: the kind of seed that is most common in
it. The tree below has to tell poppy, sesame and flax seeds apart by their length and width.

What makes a question good? It should leave two groups that are each **purer** than the one you started with. Purity is
measured by an **impurity** such as Gini: 0 for a node that holds a single kind, larger the more the kinds are
mixed. The **gain** of a question is the impurity before the split minus the impurity after it, weighting the two
groups by their size.

In the **You** mode you ask the questions. Click a region in the plot (or a box in the tree) to pick the tree leaf you want to
split, choose a feature and drag the round handle to set the threshold. The gain and the class counts on both sides
update while you drag. Press **Split here** to keep the question. Your tree may ask three questions in a row.

<Simulation />

Now switch to **Algorithm**. CART does what you just did, but tries every feature and every threshold between two
neighbouring seeds, and takes the one with the largest gain. It then repeats that in each of the two new rectangles. Press **Grow the
tree** to watch it split one box at a time. The depth slider limits how many questions in a row it may ask. At "full" it keeps splitting until every
leaf is pure. Turn on the **test seeds**: they were held back and never used to choose a question.

<TryThis>

- In **You**, split the root yourself. Which feature and threshold give the largest gain? Press **Use CART’s question** to check.
- Build a tree with two questions that reaches the same training accuracy as CART with three levels. Which question comes first, and does it matter?
- Switch between **Gini** and **Entropy**. Do the best splits move? Do the numbers for the gain change?
- In **Algorithm**, grow the tree to depth 2, then to full depth. What happens to the training accuracy, and what happens to the test accuracy?
- Look at the accuracy curve for every depth. Which depth would you pick, and why not the deepest?
- Make a split that leaves one side empty. Why does the gain come out as exactly 0?

</TryThis>

## Impurity and gain

For a node with class shares p₁ … p_K, the two usual impurities are

<Formula tex={String.raw`\text{Gini} = 1 - \sum_{k} p_k^2 \qquad \text{Entropy} = -\sum_{k} p_k \log_2 p_k`} />

A question splits the n samples of a node into n_L on the left (answer yes) and n_R on the right. Its gain is the impurity
decrease

<Formula tex={String.raw`\Delta I = I(\text{node}) - \frac{n_L}{n}\, I(\text{left}) - \frac{n_R}{n}\, I(\text{right})`} />

CART picks, at every node, the feature j and threshold t with the largest ΔI, and it only tries thresholds halfway
between two neighbouring values. It then recurses on both sides. A leaf predicts its most common class. Nothing stops it
but the depth limit or a pure leaf, so without a limit it can memorise noise: perfect on the training seeds, worse on new
ones.

**Takeaway:** a tree is a list of axis-aligned questions, found greedily by the largest impurity decrease. It is easy to
read and needs no scaling of features, but it overfits unless you limit its depth.
