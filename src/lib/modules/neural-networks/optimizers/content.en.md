<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Training a neural network means walking downhill on a **loss surface** you cannot see. A real network has thousands of
parameters, so the surface lives in thousands of dimensions. All you ever learn is local: at the point where you
stand, the **gradient** tells you which way is uphill and how steeply. An **optimiser** is the rule that turns this
slope into the next step:

- **Gradient descent** takes a step against the gradient, as long as the gradient says, scaled by the learning rate η.
- **Momentum** keeps a velocity, like a ball rolling downhill: steps in a consistent direction add up, zig-zags cancel.
- **Nesterov** momentum looks ahead: it measures the slope where the velocity is about to carry it.
- **Adam** keeps running averages of the gradient and of its square and scales every parameter's step on its own.

Here two parameters stand in for the thousands. The **ravine** is a long, narrow valley tilted against the axes. The
**banana** is a curved valley with a nearly flat floor. Both are famously awkward for plain gradient descent.

In the **You** mode you are the optimiser, in the fog: the contour lines are hidden. You see the arrow that points
downhill at your position, the loss at every point you visited, and nothing else. Click on the map to walk towards that
point (a single step has a maximum length), or step along the arrow with the button and set its length with the
slider. You have 15 steps, and the lowest loss you reach counts. After the last step the map is revealed.

<Simulation />

Then switch to **Algorithm**. The contours are visible, and one optimiser walks from the same start. Pick the
optimiser, set its learning rate (on a log scale) and, for momentum and Nesterov, μ, and press play. The chart shows
the loss after each step on a log axis, so a straight line down means the loss shrinks by a constant factor per step.
**All four** draws the four optimisers at once, each with settings that were tuned for the surface. The scoreboard
compares the lowest loss within 15 steps, yours against the chosen optimiser's, and it spans orders of magnitude, so
read the exponents. If the loss blows up, the path leaves the map and a note says so: the learning rate was too big.

What you will see on the **ravine**: gradient descent crosses the valley again and again and creeps along it; its step
size is limited by the steep direction (above η = 2/25 = 0.08 it diverges), but the valley floor needs big steps.
Momentum averages the zig-zag away and runs along the floor. Adam helps much less here than you might expect: it
rescales the _x_ and _y_ coordinates separately, but this valley is tilted, so no pair of per-coordinate step sizes
matches it. On the **banana**, where the gradient is tiny along the floor, Adam's rescaling pays off.

<TryThis>

- In the **You** mode, can you beat plain gradient descent on the ravine within 15 steps? Where did you lose most? Do your steps zig-zag like the algorithm's?
- In **Algorithm** mode, select gradient descent on the ravine and raise the learning rate step by step. Where does it start to diverge? Compare with 2/25 = 0.08.
- Choose momentum on the ravine and raise μ to 0.9 at a learning rate of 0.05. What happens to the path and to the loss chart? What does the ball do at the bottom of the valley?
- Compare Adam on the ravine and on the banana with 100 steps. On which surface does it do better than gradient descent?
- On the banana, how many steps does each optimiser need to get below a loss of 0.01? Use the scrubber and the loss chart.
- Switch to **all four** and set the learning rates to the same value. Which optimiser is the most sensitive to it?
- Pick **Two valleys** and walk in the fog. The arrow points into the shallow valley. Can you find the deeper one within 15 steps?
- On **Two valleys**, choose momentum and move μ from 0.5 to 0.9 in small steps. In which valley does the path end each time?
- On **Two valleys**, raise Adam's learning rate from 0.1 to 0.3. What changes, and is the run with 0.3 better within 15 steps?

</TryThis>

---

## Two valleys

Choose the surface **Two valleys**. A shallow valley (loss 0.60) lies next to a deeper one (loss 0), with a ridge between
them that peaks at 1.32 on its lowest crossing. You start at a loss of 7.3 on the shallow side. Every optimiser only
knows the slope where it stands, and here the slope points into the shallow valley.

With the default settings in **all four**, gradient descent, Nesterov and Adam settle in the shallow valley at 0.60, the
**local minimum**. Only momentum (η = 0.05, μ = 0.7) has enough speed when it reaches the ridge to roll over it, and it
ends in the deep valley, the **global minimum**: 0.012 after 15 steps. More momentum does not simply mean better: with
μ = 0.9 the path crosses into the deep valley, overshoots and rolls back to the shallow one. Which valley a run ends in
jumps back and forth as you change η or μ. In the fog you have an advantage the optimisers lack: you can decide to walk
against the arrow and explore.

The loss surface of a real network has many such valleys. That is one reason why training the same network from
different random starts gives different results. In practice, though, the valleys a large network ends up in tend to be
about equally good.

---

## Four update rules

Gradient descent steps against the gradient, with learning rate η:

<Formula tex={String.raw`\theta \leftarrow \theta - \eta\,\nabla f(\theta)`} />

Momentum adds a velocity v with decay μ (typically 0.9):

<Formula tex={String.raw`v \leftarrow \mu v - \eta\,\nabla f(\theta), \qquad \theta \leftarrow \theta + v`} />

Nesterov applies the same velocity, but corrects it with the slope at the look-ahead point. Adam keeps a running mean
m of the gradient and a running mean s of its square, separately for every parameter, and divides one by the root of
the other:

<Formula tex={String.raw`m \leftarrow \beta_1 m + (1-\beta_1)\,g, \quad s \leftarrow \beta_2 s + (1-\beta_2)\,g^2, \quad \theta \leftarrow \theta - \hat\eta\,\frac{m}{\sqrt{s}+\varepsilon}`} />

with the bias-corrected learning rate

<Formula tex={String.raw`\hat\eta = \eta\,\frac{\sqrt{1-\beta_2^{\,t}}}{1-\beta_1^{\,t}}`} />

where g = ∇f(θ), t counts the steps, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. These are the rules scikit-learn uses to train
its neural networks, and the Python snippet above runs them on the surface you chose.

**Takeaway:** the learning rate matters more than the optimiser's name: too big diverges, too small crawls. Momentum
helps in narrow valleys, and Adam's per-parameter scaling helps when parameters have very different gradient sizes. It
is the usual default in practice, but it is not a magic fix, and on a tilted valley a good momentum setting can beat it.
