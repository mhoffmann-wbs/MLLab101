<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A stairwell has a light switch at the bottom and one at the top. Flip either switch and the light toggles, so it is on
when **exactly one** switch is up. Plot the four cases with the bottom switch on the x-axis and the top switch on the
y-axis: the two "on" points sit on one diagonal, the two "off" points on the other. No single straight line separates
them. This is the **XOR** problem, and it is the smallest example of why one neuron is not enough.

A single neuron computes a weighted sum of its inputs and turns it into a probability. Where that sum is zero, it draws
one straight line. A **hidden layer** gives the network more lines: two hidden neurons draw two, and the output neuron
combines them, for instance as "above the first line **and** below the second". The picture of the whole network is a
band between two lines, which is exactly the shape XOR needs.

There is a catch: each neuron's output is passed through an **activation function**, a bend applied to its weighted
sum, and that bend is what makes the combination worthwhile. Without it (the identity), the second layer just adds up
sums of sums, and a stack of linear layers collapses into one linear layer, one straight line again.

In the **You** mode you set all nine parameters of a 2-2-1 network yourself: four weights and two biases for the hidden
neurons, two weights and a bias for the output neuron. The left chart shows the switches with the decision region of the
whole network and the line where each hidden neuron changes sides. The right chart shows the same four points **after**
the hidden layer, at (h₁, h₂), together with the output neuron's line. That is the key view: points that no line
separates in the switch space can become separable once the hidden layer has moved them. Below, the network diagram
follows one input through all the units. The score is the **log loss** (lower is better) and the number of points on the
right side.

<Simulation />

Switch to **Algorithm**. It trains _your_ network with the activation you chose: full batch, so all four points at once,
with Adam or plain gradient descent. The decision region, both lines and the hidden-space picture follow each epoch, and
the loss curve shows where the training is heading. If you start from weights that cannot work, you can see why. With
the step activation, no gradient reaches the hidden layer. With no activation, the network cannot do better than a
constant 50 %. And if both hidden neurons are identical, they stay identical.

<TryThis>

- Choose **Step** and find weights that solve XOR by hand. Hint: let h₁ mean "at least one switch is up" (like OR), h₂ mean "both are up" (like AND), and let the output be on when h₁ is on and h₂ is off. The values can be large: a step is sharpest when the weights are.
- Choose **None**. Try to get all four points right, then look at the decision region. What shape does it always have, and how low can the log loss go?
- Pick **tanh**, switch to **Algorithm** and press the button. Watch the lines in the left chart move, and the four points in the right chart slide until a line separates them.
- Press **Set all weights to 0** and run the algorithm. The loss stays at ln 2 ≈ 0.693. Both hidden neurons are identical and the gradient is exactly zero. Now set h₁'s two input weights to 0.5, h₂'s to −0.5 and both output weights to 0.5, and run again.
- Compare **tanh** and **ReLU** from the same start, with Adam. Which loss curve drops first, and does either of them get stuck?
- Use **Gradient descent** instead of Adam with the sigmoid activation. How many epochs does it take compared with Adam at its default learning rate?
- Choose **Step** in Algorithm mode and watch the network diagram: which weights move, and which do not?

</TryThis>

## The network and its activations

The hidden layer applies a weighted sum and an activation f to each input vector x. The output neuron does the same with
the sigmoid σ, so its result is a probability:

<Formula tex={String.raw`\mathbf{h} = f\!\left(W_1^{\top}\mathbf{x} + \mathbf{b}_1\right), \qquad \hat{y} = \sigma\!\left(\mathbf{w}_2^{\top}\mathbf{h} + b_2\right)`} />

The activations you can choose between are:

<Formula tex={String.raw`\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad \mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{step}(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}`} />

The sigmoid squeezes into (0, 1), tanh into (−1, 1), and ReLU cuts off everything below zero. The step jumps, so its
slope is 0 everywhere except at the jump, and backpropagation, which multiplies by the slope, passes nothing back.
Training minimises the **log loss** over the four points:

<Formula tex={String.raw`\text{log loss} = -\frac{1}{4}\sum_{i=1}^{4} \Bigl[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Bigr]`} />

**Takeaway:** hidden layers plus a non-linear activation let a network bend its decision boundary and solve what no
single line can. The step function works by hand but not for gradient descent, because it has no slope to follow. That
is why networks use smooth bends such as sigmoid and tanh, or ReLU, which has a slope wherever it is switched on.
