<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Training a network means moving every weight a little in the direction that lowers the loss. For that you need, for
each weight, the **partial derivative** ∂L/∂w: how much the loss changes if that weight grows by a tiny amount. A network
with millions of weights needs millions of these numbers, again and again, so how you get them matters.

The obvious way is to **nudge**: change one weight by a small Δw, run the network forward again and look at how the loss
moved. The ratio ΔL/Δw is an estimate of the slope. It works, but it costs one extra forward pass for every single
weight. **Backpropagation** gets all of them at once. It runs the network forward one time, keeping every intermediate
number, and then sweeps backward from the output to the input, applying the chain rule layer by layer and reusing what
the layer above has already computed.

The example here is small enough to follow by hand: one training example, a 2-2-1 network with sigmoid hidden units and
a sigmoid output, and the log loss. It has nine parameters: four weights and two biases in the first layer, two weights
and a bias in the output layer.

In the **You** mode you are the gradient. Pick a weight, nudge it with the slider and watch the loss before and after.
The app shows the slope estimate ΔL/Δw, and the chart shows what you are doing: the loss curve as that weight moves,
and the secant through your nudge. Save an estimate for each weight. A small nudge hugs the tangent, a big one is
fooled by the curve. The scoreboard counts how many of your estimates are within 10 % of the true gradient, and the
note under it counts the forward passes you spent.

<Simulation />

Switch to **Algorithm** and step through backpropagation. First the forward pass fills in z, h, ŷ and the loss. Then the
backward pass computes the **δ** of each unit, the loss's sensitivity to that unit's weighted sum, and turns each δ into
the gradients of the weights that feed it. Every step shows the formula with the numbers plugged in, fades the parts of
the network it does not use, and fills in the gradient table next to your estimates. The last step is one
gradient-descent update with the learning rate η.

<TryThis>

- Choose an output weight, for instance v₁. Estimate its gradient with a tiny nudge (0.01) and then with a large one (0.5). Which is closer to the true value, and why?
- Before you run backpropagation, estimate all nine gradients and say which weight has the largest one. Then run the algorithm and check.
- Compare the output gradients with the first-layer gradients in the table. Why are the first-layer ones so much smaller? Look at step 5: what happens to δₒ on the way back?
- Look at σ′(z) = h(1 − h) for both hidden units. A hidden unit whose h is close to 0 or 1 passes back almost nothing. What would that do in a network with many sigmoid layers?
- Run all the steps and look at the update. Did every weight move in the direction that lowers the loss? Raise η to 2: does the loss still drop after one step?
- Count the passes: how many forward passes did your nudging need for nine weights, and how many does backpropagation use?

</TryThis>

## Key formulas

A weight only reaches the loss through the weighted sum z of the unit it feeds, so the chain rule splits its gradient
in two factors:

<Formula tex={String.raw`\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w} = \delta \cdot \text{(input of that weight)}`} />

At the output, a sigmoid together with the log loss makes the first factor very simple:

<Formula tex={String.raw`\delta_o = \frac{\partial L}{\partial z_o} = \hat{y} - t`} />

One layer down, the δ of the layer above is sent back along the weights and multiplied by the slope of the activation
(σ′ = h(1 − h) for the sigmoid):

<Formula tex={String.raw`\delta_j = \Bigl(\sum_k v_{jk}\,\delta_k\Bigr)\cdot h_j\,(1 - h_j)`} />

A weight's gradient is the input it carries times the δ of the unit it feeds, and a bias is like a weight with input 1:

<Formula tex={String.raw`\frac{\partial L}{\partial w_{ij}} = x_i\,\delta_j, \qquad \frac{\partial L}{\partial b_j} = \delta_j`} />

Gradient descent then takes one step against the gradient with learning rate η:

<Formula tex={String.raw`w \leftarrow w - \eta\,\frac{\partial L}{\partial w}`} />

**Takeaway:** backpropagation is the chain rule plus reuse. Every δ is computed once and used for all the weights
behind it, so one backward pass costs about as much as one forward pass, however many weights there are. Nudging needs
a forward pass per weight, and its estimate is only as good as the nudge is small.
