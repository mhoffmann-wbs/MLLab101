<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A line through the apartments is fixed by two numbers, a slope and an intercept. So every possible line is one **point
on a map**: slope to the right, intercept upwards. Give each point a height, the MSE of its line, and the map becomes a
landscape. Contour lines connect points of equal error, just like on a hiking map, and darker bands mean lower error.
Training a model is walking downhill in this landscape until you reach the lowest point.

Start by choosing a point yourself. In the **You** mode, click the map, or focus the green dot and use the arrow keys.
The line on the right is the line that belongs to your point. The lowest point is not marked, so you have to read it
from the contours.

<Simulation />

Then switch to **Algorithm**. The lowest point now appears, and gradient descent starts from _your_ point: at every step
it looks at how the error changes around where it stands and moves a little way downhill. The learning rate sets the
length of that step, and the orange path shows where it went.

Notice how the contours are long, thin ellipses and not circles. Changing the slope by 1 € per m² moves the line by
tens of euros for the large apartments, so the MSE reacts strongly. Changing the intercept by 1 € hardly matters.
Along the slope the landscape is a steep, narrow valley, along the intercept it is almost flat. A step size that is
fine for one direction is far too big or too small for the other, and plain gradient descent zigzags across such a
valley. That is why the algorithm here first rescales the size to mean 0 and standard deviation 1. It makes the valley
round, and one learning rate works for both numbers. This is the reason behind _feature scaling_. Because of the
rescaling, the path does not cross the contours at right angles on this map. Switch the example to **Raw size (m²)** to see the
descent without the rescaling.

<TryThis>

- In the **You** mode, find the lowest point by eye. How close can you get to the best MSE? Which direction is harder to judge, along the slope or along the intercept?
- Pick a point far up in a corner, then switch to **Algorithm** and run it. Does the path run straight to the minimum, or does it bend first?
- Move the start to different corners. Does the descent always end at the same point?
- Set the learning rate to 0.9, then to 1.05. What does the path look like on the map, and what does the MSE chart show?
- Set a very small learning rate such as 0.02. After 40 steps, how far did the path get, and what would you have to change to arrive?
- Switch to **Raw size (m²)** and run the algorithm from the same start. Where does the path go first, and how far along the valley does it get in 200 steps?
- In the raw example, set the learning rate to 13.7, then to 13.9. What changes on the map? Why can you not simply take bigger steps to cross the flat valley faster?

</TryThis>

---

## The loss as a landscape

For the line ŷ = b₀ + b₁x the height of the landscape at the point (b₀, b₁) is

<Formula tex={String.raw`\text{MSE}(b_0, b_1) = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - b_0 - b_1 x_i\bigr)^2`} />

Its gradient is the vector of slopes in the two directions. It points uphill, so the algorithm goes the other way:

<Formula tex={String.raw`\nabla\,\text{MSE} = \begin{pmatrix} -\frac{2}{n}\sum_i (y_i - \hat y_i) \\[4pt] -\frac{2}{n}\sum_i (y_i - \hat y_i)\,x_i \end{pmatrix}`} />

Each step subtracts a fraction η, the learning rate, of the gradient:

<Formula tex={String.raw`\begin{pmatrix} b_0 \\ b_1 \end{pmatrix} \leftarrow \begin{pmatrix} b_0 \\ b_1 \end{pmatrix} - \eta\,\nabla\,\text{MSE}(b_0, b_1)`} />

The valley is elongated because the second derivative along b₁ is 2 · mean(x²), which is thousands of times larger
than the one along b₀, which is just 2. Standardising x makes both about equal.

**Takeaway:** every choice of parameters is a point in a landscape of errors, and training is a walk downhill. How fast
you arrive depends on the shape of the landscape, and scaling your features is what makes it round enough to walk.
