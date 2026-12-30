<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Size and distance both help to predict the rent, but the two are correlated: big apartments tend to lie further out.
A model with free weights can exploit that, giving size a large weight and distance a large opposite one. The fit looks
fine, but the model now leans hard on two features that partly cancel each other, and a small change in the data
swings both weights. **Regularisation** counters this with a **budget** for the weights: they may not grow beyond it.

The map below has one axis per weight (in euros per standard deviation, so both are comparable). Every point on it is a
model, and the contour lines show its MSE: the lowest error sits at the centre of the contours, with no budget at all.
The budget is a region around the origin. **Ridge** measures the weights with the Euclidean length ‖w‖₂ and gets a
**circle**. **Lasso** adds up the absolute values, ‖w‖₁, and gets a **diamond**.

In the **You** mode, click the map to choose your weights. If your point lies outside the budget, it is pulled back to
the edge. The best model within the budget is where the lowest contour just touches the region.

<Simulation />

Now switch to **Algorithm**. It shows exactly that touching point for the current budget, and the curve of touching
points for every budget, the _regularisation path_. The second chart shows the two weights along that path. Press
**Shrink the budget** to watch them shrink. With ridge both weights shrink smoothly towards zero but never reach it. With
lasso the diamond has corners on the axes, and the contours often touch a corner first. There one weight is exactly 0:
lasso has dropped a feature.

The second example, **Five features**, adds the number of rooms, the floor and the house number. Five weights no longer
fit on a map, so you set them with one slider each, and a bar chart compares them with the least-squares weights. Rooms
follow size closely, and the house number has nothing to do with the rent; by chance it still gets a small weight
without a budget. As the lasso budget shrinks, the features leave one after another: first the house number, then the
floor, then distance, then rooms. Size stays longest. Ridge keeps all five and even gives rooms more weight than least
squares does: it spreads the weight over features that tell the same story.

<TryThis>

- Pick **Lasso** and budget 150, then switch to **Algorithm**. Which weight is exactly 0? Raise the budget until the second weight appears. At what budget is that?
- Pick **Ridge** at the same budget 150. Do both weights survive? Compare the two MSEs and say which model is more modest.
- In the **You** mode, choose a point inside the budget with a lower MSE than any you have found so far. Can you beat the algorithm? Why can you never get below it?
- Drag the budget towards 0. Both models end at the same place, but they take different paths. How do the paths differ?
- Press **Shrink the budget** for lasso and ridge. Why does the diamond's corner, but not the circle, make a weight exactly 0?
- Switch the example to **Five features** and keep budget 250. In the **You** mode, spend the budget on size, distance and rooms only. How close do you get to the algorithm?
- In the five-feature example, switch to **Algorithm** with lasso and shrink the budget. Distance has the second-largest weight without a budget, yet it leaves before rooms. Why might that be?

</TryThis>

---

## Penalty and budget

Scikit-learn writes both models as a penalty added to the squared error. With weights w and intercept b (never
penalised), ridge and lasso minimise

<Formula tex={String.raw`\text{Ridge:}\ \lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_2^2 \qquad \text{Lasso:}\ \frac{1}{2n}\lVert y - Xw - b\rVert^2 + \alpha \lVert w\rVert_1`} />

The map shows the equivalent constrained form: the lowest MSE among all weights with a budget t,

<Formula tex={String.raw`\min_{w}\ \text{MSE}(w) \quad \text{subject to} \quad \lVert w\rVert_2 \le t \ \text{(ridge)} \quad \text{or} \quad \lVert w\rVert_1 \le t \ \text{(lasso)}`} />

For every budget t there is an α that gives the same weights, and the other way round: a large α is a small budget. The
readout in the Algorithm mode shows that α. Ridge and lasso scale α differently, so their α values are not comparable.
Because the penalty compares weights with each other, the features are standardised first. The intercept is not
penalised, so it stays at the average rent.

**Takeaway:** a budget for the weights keeps the model modest and stable when features overlap. Ridge shrinks all
weights smoothly; lasso's corners set some of them exactly to zero and so choose features for you.
