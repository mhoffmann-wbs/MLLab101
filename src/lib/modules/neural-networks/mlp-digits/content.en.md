<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A handwritten digit, scanned at 14×14 pixels, is just **196 numbers** between 0 (white) and 16 (black). A network with
one hidden layer turns those 196 numbers into a few **hidden features** and then into ten **class probabilities**, one for
each digit, that add up to 1 (a softmax). Every hidden unit has 196 input weights, one per pixel. Draw them as a 14×14
picture and you see what the unit looks for: pixels with a positive weight excite it, pixels with a negative weight
inhibit it.

The data are 600 digits from MNIST, the classic collection of handwritten digits, shrunk from 28×28 to 14×14 pixels,
60 of each kind. The **first 480 are the training set** the network learns from; the **last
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
epochs, and a strong penalty on large weights, α = 1. It reaches 89.2 % on the test digits. This is one seed; of four
other seeds, three land at the same 89.2 % and one four points lower, and that spread is part of the lesson. Play the run back epoch by epoch and watch the weight pictures turn from noise into
strokes and curves. All batches follow a fixed order (the digits are already shuffled), so the Python code below
reproduces the run exactly.

<TryThis>

- Train with **4 hidden units**. Which digits does the strip of wrong test digits show most often? Four features are barely enough to tell ten digits apart, so look for pairs that share most of their strokes.
- Compare batch size **480 (all)** with **32** for the same number of epochs. Full batch makes one update per epoch, batch 32 makes fifteen. Which loss curve drops faster per epoch?
- Set the learning rate to **1** with Adam. What do the curves do, and what does the network predict for every digit?
- Draw a **7** and then erase it bit by bit, until the network reads a **1**. How much of the digit did you have to remove?
- Press **Train** and look at the hidden units before and after training: the start is random noise, the end has structure. Does every unit end up looking like a digit?
- Train with α = **10⁻⁴** and then with α = **1**, and compare the weight pictures. With 196 weights per unit and only 480 training digits, a weak penalty leaves much of the starting noise in place: which pictures look like strokes, and which network reads the test digits better?
- Compare **16** and **32** hidden units at the same settings. The training accuracy reaches 100 % in both cases: does the test accuracy care?
- Switch the optimiser to **SGD** and train with learning rate 0.1. How many more epochs does it need than Adam?
- Switch the example to **Shifted test digits** and run the **Algorithm**. Load a few wrong test digits onto the pad: would you have any trouble reading them?
- Still in the shifted example, train your own network with **+ shifted copies (2400)**, first with 16 hidden units, then with 32. How close do you get to the accuracy on the digits as scanned?
- Set **4 hidden units** in the shifted example, with and without the shifted copies. What do the copies gain on the shifted digits, and what do they cost on the digits as scanned?

</TryThis>

---

## Shifted digits

Switch the example to **Shifted test digits**. The network is the same and so are its 480 training digits; only the
120 test digits have moved by one pixel, to the right, left, down and up in turn. To you they are the same digits. The
reference network reads 89.2 % of them as scanned, but only **59.2 %** after the shift. Your default setup does no
better: 84.2 % before, 55.8 % after.

The reason is in the weight pictures. Every hidden unit has one weight for each pixel position. Move a stroke one pixel
and it lands on other weights, some of which inhibit the unit instead of exciting it. Nothing in the network knows that
neighbouring pixels belong together: it would learn exactly as well from pixels in a fixed scrambled order.

In the **You** mode of this example you can do something about it. Choose **+ shifted copies (2400)** and the network
trains on every training digit plus four copies moved one pixel right, left, down and up. The label of a copy is the
label of the original. This is called **data augmentation**: you show the model the changes that should not matter.
With 16 hidden units and 30 epochs the shifted test digits rise from 55.8 % to 79.2 %; with 32 units to 82.5 %. Shift
invariance has a price: the network has to learn each pattern in five places, so it needs more units, and every epoch
is five times the work. The next module, **Convolution by hand**, builds the same idea into the network instead: one small kernel
slides over the whole picture, so a stroke is found wherever it sits.

---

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
network never trained on, tell you the truth. Those features are tied to pixel positions: a digit moved by one pixel
can fool the network, unless the training data show it such moves.

<MnistCredit />
