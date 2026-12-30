<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

In the convolution chapter you did one convolution by hand: a 3×3 kernel slid over a digit and made a map that lights up
where the digit has a certain stroke. Here two of those layers are stacked, and a small dense layer sits on top.

- The **first layer** has four kernels. Each one looks at a 3×3 window and answers one question, for example "is
  there a vertical edge here?". Four kernels give four maps of 14×14 values.
- **Max pooling** keeps the strongest value of every 2×2 block. That halves the maps to 7×7 and makes them a little
  tolerant of position: if a stroke moves by one pixel, the strongest value of its block often stays the same.
- The **second layer** has eight filters. Each one looks at a 3×3 window of all four pooled maps at once, so it can
  combine edges into parts of digits: an edge here and another one there make a corner or a curve. Pooling again leaves
  eight maps of 3×3 (7 is odd, so the last row and column are dropped).
- The **dense layer** at the end only sees these 8 · 3 · 3 = 72 numbers and turns them into ten class probabilities.

The data are the same 600 digits as before, each a 14×14 picture (196 pixels): the first 480 train the network, the last 120 are the test set. Every run
is the same 20 epochs of Adam (learning rate 0.01, batches of 32) from the same random start.

In the **You** mode you design the first layer. The four kernels start as edge detectors (vertical, horizontal and the
two diagonals); change any number, load a preset, or break everything on purpose. Press **Train the rest**: your four
kernels stay fixed, with bias 0, while the second convolution and the dense layer learn around them. The curves fill in
live, epoch by epoch. Below, you can see what each stage of the net makes of the digit on the pad, and which test
digits it gets wrong. Before you train, layer 1 already shows your kernels at work; layer 2 still has its random start.

<Simulation />

In the **Algorithm** mode nothing is fixed: the first-layer kernels are learned like all the other weights. This run
starts by itself in the background a moment after the page has loaded (it takes a few seconds), so that the scoreboard
has a target as soon as you finish your own run. Its learned kernels are drawn as small heatmaps, first layer and second
layer, and all the maps below now belong to the learned net.

---

## What the two runs reach

With the four edge kernels, the net reaches **89.2 %** on the test digits after 20 epochs and a test loss of 0.296.
The net that learns everything reaches **90.8 %** and a test loss of 0.394. On 120 test digits one digit is 0.8
percentage points, so the learned net is ahead by two digits: hand-made edge kernels hold their own. But look at the
loss, which tells a different story. The edge net fits the training digits better (training loss 0.033 against 0.077)
and is also less surprised by the test digits. The learned net has the freedom to find its own kernels, and with only
480 training digits it uses that freedom to fit them too closely: its test loss is lowest around epoch 9 (0.30) and then
climbs again while its training loss keeps falling. Accuracy only counts hits; the loss also punishes being sure and
wrong.

Some other first layers, after the same 20 epochs: four blurs (all kernels equal to a 3×3 mean) 87.5 %, four identity
kernels (the net sees the raw pixels) 80.8 %, one vertical edge repeated four times 84.2 %, a vertical edge, a
horizontal edge, a blur and a centre-surround kernel 90.8 %. Four different kernels beat one kernel repeated four times (that gives four identical maps, so it is really one filter). And four zero kernels give **6.7 %**, which is guessing: every map is 0, so every layer after the first sees
nothing, and the loss stays at 2.32, which is ln 10, the loss of giving every digit the same probability.

Your net also gets off to a faster start: after epoch 4 the edge net is at 85.8 %, the learned net at 83.3 %, and after
epoch 2 it is 79.2 % against 65.8 %. The learned net needs a few epochs to find its kernels; at epoch 5 it overtakes
(90.0 % against 87.5 %) and stays ahead or level on accuracy most of the time, while its test loss is the higher one
from epoch 10 on.

The first layer is only 40 of the 1066 parameters, and it decides what the rest can ever see.

<TryThis>

- Set all four kernels to **Zero** and train. What do the feature maps look like, and why can the rest of the network not learn anything?
- Set all four to **Blur** and train, then give each filter a different edge preset. Which loss is lower at epoch 20?
- Design one kernel of your own, for example "bright centre with a dark ring", and replace one filter with it. Does the scoreboard move?
- In **Algorithm** mode, compare the learned layer-1 kernels with the edge presets. Do any of them look like an edge (a row or a column of the same sign), or do they look like something else?
- Draw a digit, then press **Shift one pixel right**. Which maps change a lot, and which change less? The pooled rows should change less than the full-size rows. (Averaged over the 120 test digits, the shift changes the first-layer ReLU maps of the edge net by 93 % of their size and the pooled maps by 54 %; for the learned net it is 51 % and 35 %.)
- Look at the wrong test digits of the learned net and of your net. Are they the same digits?
- Read the accuracy curves of both runs. Which one is ahead after 5 epochs, and which after 20?

</TryThis>

---

## The formulas

A convolution layer with input maps _a_<sub>c</sub> and one kernel _K_<sub>o,c</sub> of size 3×3 for every pair of an
output filter _o_ and an input map _c_ computes, for every position (_y_, _x_) (outside the image the input is 0):

<Formula tex={String.raw`z_o(y,x) = b_o + \sum_{c}\sum_{u=0}^{2}\sum_{v=0}^{2} K_{o,c,u,v}\; a_c(y+u-1,\;x+v-1)`} />

followed by the ReLU, max(0, _z_). This is a cross-correlation (the kernel is not flipped), as in every CNN library.
**Max pooling** keeps the largest value of every 2×2 block, per map:

<Formula tex={String.raw`p_c(i,j) = \max_{u,v\in\{0,1\}} a_c(2i+u,\;2j+v)`} />

In backpropagation the gradient only flows to the position that held the maximum; the other three get none.

**Counting parameters.** A kernel's weights are shared across all positions, which keeps the count small:

<Formula tex={String.raw`\underbrace{4\cdot(1\cdot 9)+4}_{40}\;+\;\underbrace{8\cdot(4\cdot 9)+8}_{296}\;+\;\underbrace{72\cdot 10+10}_{730}\;=\;1066`} />

The one-hidden-layer network of the previous digits module (32 hidden units) has 196 · 32 + 32 + 32 · 10 + 10 = 6634
parameters, more than six times as many, and it reads each pixel with a separate weight. The CNN reuses the same few
weights everywhere, which is why it can be so much smaller.

**Takeaway:** a convolution layer asks the same question at every position, pooling makes the answers a little
independent of where exactly they were found, and a second layer combines them into larger parts. You can design the first
layer by hand and it works: four edge kernels come within two test digits of a net that learns every layer, and with
little data they even generalise a little more calmly.

<MnistCredit />
