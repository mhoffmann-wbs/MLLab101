<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A category such as an ingredient, a product, a word or a user is just an id to a computer. If you turn it into numbers
with one-hot codes (see **Encoding categories**), every two categories are exactly equally different: flour is as far
from butter as it is from lettuce. That throws away what you would most like to know, namely which categories behave
alike.

An **embedding** gives each category a point instead, so that categories that are used alike sit close together. The
points are not designed by hand but learned from data. Here the data are recipes: twelve ingredients and 114 dishes
(baking, breakfast and salad, and a few ingredients such as egg, milk and sugar belong to more than one kind). Two
ingredients that were in the same dish form a pair, which gives 1070 ordered pairs in all. The same idea gives words,
products or users their vectors, usually with many more than two dimensions; here two keep the picture drawable.

The model behind the map is a guessing game. Given one ingredient _a_, it predicts which other ingredient is its
partner, and it does that from distances alone: the closer an ingredient is to _a_ on the map, the likelier it is
called. The score, the **loss**, is the average of −log P(partner | _a_) over all observed pairs. A map is good if
the partners that were really seen get high probabilities.

In the **You** mode, place the ingredients yourself. Drag the points, or select one and move it with the arrow keys.
After you select an ingredient, the right-hand side shows the thing the loss compares: for that ingredient, how often
each other ingredient was its partner in the recipes (blue) against what your map predicts (green). The zoom slider
scales your whole map about its centre, so you can arrange the groups first and find the right scale afterwards. The
start is a circle of radius 1.5 on which baking, breakfast and salad ingredients alternate, so it is not already
solved: its loss is 5.55, far worse than guessing.

<Simulation />

In the **Algorithm** mode, the points start in a small clump near the centre, which scores almost exactly the uniform
guess. Adam then moves all twelve points, step by step, to lower the same loss. When it reaches step 200, the learned
map is laid over yours to compare.

<TryThis>

- In **You** mode, press **All on one spot**. The loss is 2.398 (= log 11): the map says nothing, so it guesses uniformly among the 11 other ingredients.
- Press **Back to the circle** and put the three groups together: flour, sugar and butter; oats, honey and milk; lettuce, tomato, cucumber, olive oil and cheese. If you keep the groups 3 or 4 units apart, is the loss better or worse than all on one spot? Then use the zoom slider to shrink the map and find the lowest loss.
- Why is a map with the right groups but large distances so bad? Select butter and look at the green bars: what does your map predict for lettuce?
- Where do you put the egg? It is in baking, breakfast and salad dishes. Try it inside the baking group, then in the middle between the groups, and compare the loss.
- Select cheese. It appears only in salads, but with five different partners. Which bars on the learned map are longest, and how well do the nearest neighbours of cheese match the recipes?
- In **Algorithm** mode, watch the loss: how many steps does it take to drop from 2.39 below 2.0, and how much does it still gain in the last 100 steps?
- At step 200, compare the loss of your map and the learned map. How close is your best hand-made map to 1.787, and which pairs make the difference?
- The learned map is shown rotated and shifted onto yours. Does that change its loss? Try to see why with the formula for P(b | a).

</TryThis>

---

## What the numbers show

A map with all points on one spot has the loss log 11 = 2.398, which is also where the algorithm starts (2.393, the
points are a little apart). After 10 steps the loss is 1.954, after 25 steps 1.924, after 50 steps 1.798, after 100
steps 1.787 and after 200 steps 1.787 (1.7869). Most of the work, getting the groups apart, happens in the first
steps; the remaining ones fine-tune the distances.

The loss is sensitive to scale. On this map **distance is probability**: the model turns a distance into a share, so a
point that is far away from _a_ gets a tiny probability. If two groups are placed far apart, then every pair that does
cross between them (egg, milk and sugar link baking, breakfast and salad) is almost impossible for the map, and −log of
a tiny number is big. One hand-made map with the right three groups scores 2.38 at one size, 3.9 when every distance is 1.5 times larger
and 1.90 at 0.6 times the size: from "worse than guessing" to good by zooming alone. The learned map has the same
shape at the right scale: stretched to twice its size, it falls from 1.787 to 2.615, and shrunk to half, to 2.06.

The nearest neighbours on the learned map read like the recipes. Flour is nearest to butter, sugar and milk; oats to
honey, milk and sugar; lettuce to tomato, olive oil and cucumber; cheese to olive oil, tomato and lettuce. Egg
sits in the middle with milk, sugar and olive oil as neighbours: it is a bridge between the kinds of dish, and the map
has to put it between the groups. A careful hand layout, with the egg between the groups, stays near 1.90 (the
learned map 1.787), because the algorithm also fixes the small distances inside a group, which are not easy to judge
by eye.

Finally, the loss only depends on distances, so rotating, mirroring or shifting a map does not change it. That is why
the learned map is moved onto yours before the two are compared: it is the same map in another position.

---

## The formulas

With _e_<sub>i</sub> the point of ingredient _i_, the model says that ingredient _b_ is the partner of _a_ with
probability

<Formula tex={String.raw`P(b \mid a) = \frac{\exp\left(-\lVert e_a - e_b\rVert^2\right)}{\sum_{j \neq a} \exp\left(-\lVert e_a - e_j\rVert^2\right)}`} />

(a softmax over the negative squared distances; an ingredient is never its own partner). The loss is the mean over the
_N_ observed ordered pairs (_a_, _b_):

<Formula tex={String.raw`L = -\frac{1}{N}\sum_{(a,b)} \log P(b \mid a)`} />

With _d_<sub>aj</sub> = ‖_e_<sub>a</sub> − _e_<sub>j</sub>‖², _c_<sub>aj</sub> the number of pairs (_a_, _j_) and
_n_<sub>a</sub> = Σ<sub>j</sub> _c_<sub>aj</sub>, the gradient is

<Formula tex={String.raw`\frac{\partial L}{\partial d_{aj}} = \frac{c_{aj} - n_a\,P(j \mid a)}{N}, \qquad \frac{\partial d_{aj}}{\partial e_a} = 2\,(e_a - e_j)`} />

Read the first part as pull and push: if _j_ was seen with _a_ more often than the map predicts (_c_<sub>aj</sub> larger
than _n_<sub>a</sub>·P(_j_ | _a_)), the derivative is negative, so gradient descent shrinks the distance and pulls _j_
towards _a_. If the map predicts _j_ more often than it was seen, the distance grows and _j_ is pushed away. The map is
at rest when, for every ingredient, the predicted shares equal the observed ones, which is what the two bar charts show.

This is the idea of **stochastic neighbour embedding** (SNE, the ancestor of t-SNE), here with the points learned as
the weights of an embedding layer. **word2vec** uses a similar guessing game for words but replaces the distance with
a dot product: P(_b_ | _a_) is a softmax over the scores _u_<sub>b</sub>·_v_<sub>a</sub> of two tables of vectors.
That changes the geometry. With distances, only closeness counts and a map can be rotated freely. With dot products,
the length of a vector matters too (it can make a word more or less predictable) and only rotations that keep the two
tables consistent are free. In both, the learned points are a by-product of a prediction task, and **PCA** (see the module of that name) is the linear cousin that needs no prediction task at all.

**Takeaway:** an embedding replaces the id of a category with a point, learned so that categories used alike sit
close. Its loss compares what the map predicts for the partners of every category with what the data show, so on a
map distance is probability: too far apart is as wrong as too close. The map is only determined up to rotation,
mirroring and shifting, and the same recipe with more dimensions gives the vectors behind words, products and users.
