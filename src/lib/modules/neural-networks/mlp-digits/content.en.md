<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A handwritten digit, scanned at 8×8 pixels, is just **64 numbers** between 0 (white) and 16 (black). A network with one
hidden layer turns those 64 numbers into a few **hidden features** and then into ten **class probabilities**, one for
each digit, that add up to 1 (a softmax). Every hidden unit has 64 input weights, one per pixel. Draw them as an 8×8
picture and you see what the unit looks for: pixels with a positive weight excite it, pixels with a negative weight
inhibit it.

The data are 600 digits, 60 of each kind. The **first 480 are the training set** the network learns from; the **last
120 are the test set**, which it never sees while training, so its accuracy there tells you how well it has really
learnt to read.

In the **You** mode you decide how to train: how many hidden units, which optimiser, how big a step (learning rate),
how many digits per update (batch size), how many passes over the data (epochs), how strongly large weights are
penalised (α), and the seed of the random start. Press **Train** and watch it learn live, one epoch at a time: the
loss falls, the accuracy on the training digits climbs, and the accuracy on the test digits shows whether that
carries over. Below, the hidden units are drawn as weight pictures (at the start they are pure noise), you can paint a
digit on the pad and see the ten probabilities, and a strip shows the test digits the network gets wrong. Your score is
the **test accuracy** (higher is better).

<Simulation />

Switch to **Algorithm** for the reference setup: 32 hidden ReLU units, Adam with learning rate 0.01, batches of 32, 40
epochs. It reaches about 95 % on the test digits. This is one seed; other seeds land a few points higher or lower, and
that spread is part of the lesson. Play the run back epoch by epoch and watch the weight pictures turn from noise into
strokes and curves. All batches follow a fixed order (the digits are already shuffled), so the Python code below
reproduces the run exactly.

<TryThis>

- Train with **4 hidden units**. Which digits does the strip of wrong test digits show most often? Four features are barely enough to tell ten digits apart, so look for pairs that share most of their strokes.
- Compare batch size **480 (all)** with **32** for the same number of epochs. Full batch makes one update per epoch, batch 32 makes fifteen. Which loss curve drops faster per epoch?
- Set the learning rate to **1** with Adam. What do the curves do, and what does the network predict for every digit?
- Draw a **7** and then change it, one pixel at a time, until the network reads a **1**. How much of the digit did you have to remove?
- Press **Train** and look at the hidden units before and after training: the start is random noise, the end has structure. Does every unit end up looking like a digit?
- Compare **16** and **32** hidden units at the same settings. The training accuracy reaches 100 % in both cases: does the test accuracy care?
- Switch the optimiser to **SGD** and train with learning rate 0.1. How many more epochs does it need than Adam?

</TryThis>

## The network

The hidden layer turns the pixel vector **x** (values scaled to 0–1) into 16, 32 or so features with a ReLU. The output
layer turns those into one score per digit and the softmax turns the scores into probabilities:

<Formula tex={String.raw`\mathbf{h} = \mathrm{ReLU}\!\left(W_1^{\top}\mathbf{x} + \mathbf{b}_1\right), \qquad \mathbf{p} = \mathrm{softmax}\!\left(W_2^{\top}\mathbf{h} + \mathbf{b}_2\right)`} />

<Formula tex={String.raw`\mathrm{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{10} e^{z_j}}`} />

Training minimises the **cross-entropy**: with the true digit written as a one-hot vector **t** (a 1 for the right
class, 0 elsewhere), each digit costs −log of the probability given to the right class, averaged over the training
set. The penalty α · Σ w² keeps weights small.

<Formula tex={String.raw`\text{loss} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{10} t_{ik}\,\log p_{ik}`} />

**Takeaway:** a hidden layer learns its own features from raw pixels, and the weight pictures show them. What you
choose (size, learning rate, batch size, epochs) decides how well that works, and only the test digits, which the
network never trained on, tell you the truth.
