<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

How would you name a bird you have never seen? You would compare it with birds you know: the ones that look most like it.
**K-nearest neighbours** (k-NN) does exactly that. There is no training step and no formula to fit. The measured birds
_are_ the model. To classify a new bird, find the **k** measured birds closest to it and let them **vote**. The species
with the most votes wins.

Here, each bird has a wing length and a beak length, so it is a point on a map, and "close" means a short straight-line
distance on that map. Both features are on similar scales here. That matters, because a feature with big numbers would
dominate the distance (the chapter on feature scaling comes back to this).

In the **You** mode you are the algorithm. A new bird (the circle with the question mark) appears. Look at the birds
around it, decide on a species and press its button. Only then are its **k** nearest neighbours revealed: the lines run
to the neighbours, and the dashed circle reaches exactly as far as the k-th one. After the vote, drag the new bird around
and watch the neighbours and the vote change. Nine new birds are on the list, and the scoreboard compares your hit rate
with the algorithm's.

<Simulation />

Switch to **Algorithm**. Now the vote is asked at _every_ position of the map, and each region takes the colour of the
winning species. With **k = 1** the boundary follows every single bird, so one odd bird carves out its own island. That
is _overfitting_: the model memorises. A larger k averages over more birds, so the boundary smooths out. The chart shows
how well each k does when every bird is classified from all the _others_ (leave-one-out, so a bird never votes for
itself). **Sweep k** steps through all values.

<TryThis>

- In the **You** mode, set k = 1 and play all nine birds. Then play again with k = 7. Which k gives the algorithm more hits, and what about yours?
- Find a bird whose class you are sure of but where k = 1 gets it wrong. What does the single nearest bird look like?
- Set k to an even number and look for a tie in the vote. Which species does the algorithm choose?
- In **Algorithm**, sweep k. Which values give the smoothest boundaries, and where does the accuracy curve flatten out?
- Set k = 25. Which small group of birds gets swallowed by its bigger neighbours?

</TryThis>

## Distance and vote

The distance between two birds with wing length w and beak length b is the Euclidean (straight-line) distance:

<Formula tex={String.raw`d(\mathbf{x}, \mathbf{x}') = \sqrt{(w - w')^2 + (b - b')^2}`} />

Let N<sub>k</sub>(x) be the k training birds with the smallest distance to the new bird x. Each of them votes for its own
class, and the prediction is the class with the most votes:

<Formula tex={String.raw`\hat{y}(\mathbf{x}) = \arg\max_{c} \sum_{i \in N_k(\mathbf{x})} \mathbf{1}\,[\,y_i = c\,]`} />

The share of votes, count divided by k, is also a rough class probability, and it is what shades the regions' colour
strength. k is not learned from the data. You choose it, and you judge the choice on birds the model has not used
for the vote, which is what leave-one-out does.

**Takeaway:** k-NN classifies by looking at the closest known examples. A small k follows the data closely and is
easily fooled by noise. A large k is calmer but blurs real structure. Because everything rests on distances, the
features must be on comparable scales.
