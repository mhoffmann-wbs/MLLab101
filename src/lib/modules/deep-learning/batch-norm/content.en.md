<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

In the **Backpropagation** module you saw a gradient shrink as it travelled back through sigmoid layers. A deep
sigmoid network has a second, quieter problem on the way forward. Each sigmoid squeezes its input into the range 0 to
1, so the differences between the rows of a batch get smaller layer by layer. After a few layers a unit sees almost
the same value for every row of the batch: it can no longer tell the rows apart, and neither can the layers after it.
The gradient that reaches the first layers is tiny for the same reason.

**Batch normalisation** repairs this inside the network. For every unit it looks at the values the unit takes over
the rows of the current batch, subtracts their mean and divides by their spread, so the unit's values over the batch
have mean 0 and spread 1 again. Then it lets the network choose how much it wants back: a scale γ and a shift β,
learned like any other weight.

The example is the tidal-flat map from the last two modules, with a deeper network: six hidden layers of 16 sigmoid
units, trained by plain gradient descent on batches of 20 spots (three updates per epoch) for 100 epochs.

In the **You** mode, you normalise one unit by hand. Take the network without batch norm at its start and the first
batch of 20 spots. Pick a hidden layer and a unit; in layer 3, unit 0, the 20 values _z_ the unit takes lie between
−0.0136 and 0.0109, a spread of 0.006 (the grey rings sit in one clump on the axis). The sigmoid turns them into 20
outputs that differ by about 0.0014, practically one number. Choose the shift μ̂ and the spread σ̂ so that
x̂ = (z − μ̂) / σ̂ has mean 0 and spread 1, then look at what γ and β do to the values that go into the sigmoid. Your
score is the average distance of your x̂ from the exact standardisation, so 0 is perfect. **Show the exact values**
reveals what batch norm computes, ε included. Below the charts, the strip shows how much one unit's values vary over the
batch in each of the six layers, with and without batch norm.

<Simulation />

In the **Algorithm** mode, both networks train, epoch by epoch, from the same start and on the same batches. Only one
standardises. Beside the loss curves you see how large the gradient is in each of the seven dense layers on the first
batch, at the epoch you are looking at. Drag the epoch slider to look at any earlier epoch.

<TryThis>

- In **You** mode, move μ̂ and σ̂ until the readout for x̂ reads mean 0.000 and a spread of 0.891. Why is the spread not 1? Open **Show the exact values** and look at ε.
- With x̂ done, set γ = 3 and β = 2. Where does the cloud of outputs σ(y) go on the sigmoid curve, and how does their spread compare with the unnormalised one?
- Switch to layer 1 and then layer 6 and normalise a unit again. In which layer is σ̂ smallest, and why does a slider that works for layer 1 not work for layer 6?
- In the strip, compare the two lines at layer 6. How much of the original spread is left without batch norm, and with it?
- In **Algorithm** mode, train with learning rate 0.3. How does the loss without batch norm change over 100 epochs, and what does its map look like at epoch 100?
- Slide the epoch back to 0, then forward. In the gradient chart, which layers of the plain network get a gradient of less than a millionth?
- Train with learning rates 0.1, 0.3 and 1. How many epochs does the batch-norm network need to get below a loss of 0.5 on the training spots? Does the plain network ever move?
- Look at the running mean and variance in the readout at epoch 0 and at epoch 100, and compare them with the batch values.

</TryThis>

---

## What the numbers show

In layer 3, unit 0, standardising the 20 values turns a clump of width 0.006 into a cloud that fills the steep middle
part of the sigmoid: the spread of the outputs goes from 0.0014 to 0.19, a factor of 140. Do it for every unit and every
layer and the rows of the batch stay distinguishable all the way through. The strip shows it for all 16 units of each
layer at the start. Without batch norm, the spread over the batch of one unit's value is 0.148 in layer 1, 0.021 in layer
2, 0.004 in layer 3, 0.0005 in layer 4, 0.00007 in layer 5 and 0.000009 in layer 6. With batch norm it stays between 0.11 and
0.15 in all six. (In the first layer both networks see the same inputs, so both have the spread 0.148.)

The gradient follows. On the first batch the mean size of |∂L/∂W| per dense layer, from the first layer to the output
layer, is

- without batch norm: 3.2·10⁻⁷, 1.2·10⁻⁷, 7.5·10⁻⁷, 4.8·10⁻⁶, 3.2·10⁻⁵, 2.8·10⁻⁴ and 5.9·10⁻³;
- with batch norm: 0.41, 0.050, 0.019, 0.014, 0.011, 0.013 and 0.068.

The first layer's gradient is about a million times larger with batch norm. Plain gradient descent multiplies it by the
learning rate, and a millionth of a step goes nowhere: without batch norm the training loss stays at 0.691 for 100
epochs at learning rate 0.3 (0.692 at learning rate 1), which is guessing 50 : 50, and the map is one flat colour. Only
the last layers get a gradient of any size, and they have nothing useful to work with: their inputs are nearly the
same for every spot. The same happens at learning rates 0.1 and 1 (the validation loss ends at 0.703 and 0.714). With batch norm, learning rate 0.3 reaches a training loss of 0.627 after 10 epochs, 0.396
after 30 and 0.388 after 60, and ends at a validation loss of 0.450, against 0.704 without. Learning rate 1 is faster
still (0.463 after 10 epochs), learning rate 0.1 slower (0.674).

A second look at the gradient chart shows batch norm's effect is not a one-off at the start. After training with
learning rate 0.3, the gradients with batch norm are 3.5·10⁻³ in layer 1 and 1.6·10⁻² at the output: they are smaller
because the loss is smaller, but the first layer is no longer a million times behind.

---

## Training and evaluation are different

During training, batch norm uses the batch's own mean and spread, so the output for one spot depends on the other 19 spots
it shares a batch with. That is a strength (the statistics are always fresh) and also the weak point. When you ask the network
about a single new spot, there is no batch. So batch norm keeps a **running average** of every unit's batch mean
and batch variance during training, and in evaluation uses those instead, with no dependence on other rows. The
loss curves and the maps in this module all use evaluation mode. In the readout of the **Algorithm** mode you can compare,
for the unit you picked, the batch values with the running averages the network will use: for layer 3, unit 0 at epoch
100 they are −0.096 and 0.0217 on the batch and −0.097 and 0.0223 as running averages. A running average lags behind
a unit that is still changing, which is one reason why validation can differ from training with batch norm.

---

## The formulas

For one unit, with _z_<sub>i</sub> its value on row _i_ of a batch of _n_ rows, batch norm computes

<Formula tex={String.raw`\mu_B = \frac{1}{n}\sum_{i=1}^{n} z_i, \qquad \sigma_B^2 = \frac{1}{n}\sum_{i=1}^{n}(z_i - \mu_B)^2`} />

<Formula tex={String.raw`\hat{x}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}}, \qquad y_i = \gamma\,\hat{x}_i + \beta`} />

where ε = 10⁻⁵ keeps the division safe (and matters here: σ²<sub>B</sub> is 3.9·10⁻⁵ in the example, so x̂ ends with spread 0.89),
and _y_<sub>i</sub> is what goes into the sigmoid. γ and β are learned, starting at 1 and 0. Setting γ = √(σ²<sub>B</sub> + ε)
and β = μ<sub>B</sub> would undo the normalisation, so the network loses no freedom, it only gets a better-behaved
starting point.

In evaluation the batch's statistics are replaced by running averages, updated after every batch with momentum _m_ = 0.1:

<Formula tex={String.raw`r_\mu \leftarrow (1-m)\,r_\mu + m\,\mu_B, \qquad r_{\sigma^2} \leftarrow (1-m)\,r_{\sigma^2} + m\,\tfrac{n}{n-1}\,\sigma_B^2`} />

(The factor n / (n − 1) turns the batch's variance into the unbiased estimate, as PyTorch does. Keras uses the
batch's variance as it is, and in Keras the `momentum` is the weight of the old value, 0.9 in place of 0.1, so evaluation numbers
differ slightly.)

**Feature scaling** does the same to the inputs, once, before training: subtract the mean, divide by the spread.
Batch norm is that idea inside the network, redone for every unit and every batch, because what a layer's inputs look
like keeps changing while the layers before it learn. For the vanishing gradient, look again at the **Backpropagation**
module: batch norm is one of the cures, next to other activation functions (ReLU) and careful initial weights.

**Takeaway:** in a deep sigmoid network the rows of a batch blur together layer by layer, and the gradient that reaches
the early layers disappears with them. Batch norm standardises each unit over the batch and lets γ and β put back
what the network needs, so a network that did not learn at all trains in a few epochs. The price is that a row's output
depends on the rest of its batch while training, and evaluation has to use running averages instead.
