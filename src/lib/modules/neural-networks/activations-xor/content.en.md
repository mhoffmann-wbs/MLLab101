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
- Switch the example to **Sprinkler (circle)** and set 3 hidden units. Drag the three lines into a triangle around the circle. How many training sensors can you get right, and how many new ones?
- Try 4, 5 and 6 units by hand. Then switch to **Algorithm** and compare its score on the training sensors and on the new ones with yours.
- With 3 units, step through the random starts with **tanh**, then with **ReLU**. Which starts get stuck, and what shape is left in the lawn chart when they do?

</TryThis>

---

## How many hidden units? A circle on a lawn

Switch the example to **Sprinkler (circle)**. A sprinkler in the middle of a 10 × 10 m lawn waters a circle of radius
3.5 m, and 100 soil sensors at random spots report wet or dry. Each hidden unit still draws one straight line, so the
question is how many lines it takes to fence in a circle.

In the **You** mode each hidden unit is a line through two handles. The arrow shows the side the unit calls wet. Your
units are steep sigmoids, and your output neuron is an AND: it says wet only where every unit does.

<Formula tex={String.raw`h_j = \sigma\bigl(4\,\mathbf{n}_j^{\top}(\mathbf{x} - \mathbf{a}_j)\bigr), \qquad \hat{y} = \sigma\Bigl(8 \Bigl(\sum_{j=1}^{k} h_j - \bigl(k - \tfrac12\bigr)\Bigr)\Bigr)`} />

Here aⱼ is the first handle and nⱼ the unit vector at right angles to the line, pointing to the wet side. One unit can
only call one side of a line wet: at best 70 of the 100 sensors. Two units give a band, open at both ends (84). Three
are the fewest that close a region on all sides, a triangle with rounded corners (92). With four lines a square fits
the circle well (98), and a hexagon around the circle gets all 100 and 199 of 200 new sensors.

The **Algorithm** mode trains k hidden units from a random start: full batch, Adam with learning rate 0.1, 500 epochs.
The right chart collects the accuracy for 1 to 6 units and six random starts each. It shows the same steps:
56–67 % with one unit, 82–85 % with two, and from three units on nearly every training sensor right. Two things are worth a
look. Some starts get stuck: with 3 tanh units, start 6 ends as a band at 84 %, and ReLU units can die, turning off
for every sensor so that nothing passes through them any more. And on the new sensors the algorithm stays at
82–94 %, below your hexagon. It only knows the 100 sensors, and between them it places the boundary wherever the loss
is low enough. You know that the sprinkler waters a circle.

---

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
