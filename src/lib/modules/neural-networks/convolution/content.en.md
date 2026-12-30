<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A handwritten digit is a grid of 196 grey values (14×14). A fully connected network would treat each pixel as an unrelated
input, so it would have to learn "a vertical stroke" again for every spot in the image. A **convolutional layer** uses
one small pattern for the whole image instead. That pattern is the **kernel**, here 3×3 weights. Slide it over the image;
at each position multiply the nine pixels under it by the nine weights and add them up. The sum goes into the
**feature map**, and it is large where the picture under the window looks like the kernel: a vertical edge, a corner, a
bright blob.

Two more steps shrink the feature map. **ReLU** keeps the positive responses and sets the rest to zero. **Max pooling**
cuts the map into 2×2 blocks and keeps only the strongest response in each, so the map gets smaller and a stroke that
moves by a pixel still lights up the same block. A CNN does not choose its kernels by hand. It **learns** them from
data, the same way an MLP learns its weights.

In the **You** mode you work with the kernel yourself. Pick a digit and type the nine weights, or start from a preset.
Hover over a cell of the feature map (or tab to it) to see the window it came from in the image and the nine products
behind it, or press the slide button to let the window travel across the image. Then take on the task: a **hidden
kernel** has made the target map, and you edit your kernel until your feature map looks like it. The score is the mean
squared error to the target maps of all six digits (lower is better).

<Simulation />

Switch to **Algorithm**. Adam starts from _your_ kernel and changes the nine weights step by step to shrink the same
error, using the gradient of the MSE. The kernel, the feature maps and the loss curve (on a log scale, because the error
falls by many orders of magnitude) follow each step. At the end the panel shows the **least-squares** kernel. Since the
target is exactly a convolution, that kernel is the hidden one, and the error drops to zero. Gradient descent is how a
CNN does it too: it has no closed form once the layers are stacked.

<TryThis>

- Choose the **Vertical edge (Sobel x)** preset on the digit 1. Where do the strokes light up in the feature map, and where does the map turn blue?
- Switch the padding from **valid** to **same**. The feature map grows from 12×12 to 14×14. What happens in the outer ring, and why do the numbers there differ?
- Press **Shift the digit one pixel right** a few times and compare the changes of the ReLU map and the pooled map, first on the 7 or the 3, then on the 1. Does pooling make the picture steadier? (On most digits the pooled map changes clearly less. The upright 1 is an exception: its thin edges cross the borders of the 2×2 blocks, so one pixel is enough to change the pooled map as much as the full one.)
- Pick **Mystery B** and try to find it by hand before you let the algorithm run. Look at the target for an edge direction, then check your MSE.
- Choose **Vertical edge**, then flip all signs by hand. Why does a single kernel with ReLU respond to a dark-to-bright edge but not to a bright-to-dark one, and what would a CNN need to detect both? (The example **Both edges (two kernels)** answers it.)
- In **Algorithm** mode, raise the learning rate until the loss curve starts to jump. How does a smaller rate change the number of steps needed?
- Switch to **Both edges (two kernels)**. Kernel 1 is already the vertical edge. Make the MSE 0 by changing only kernel 2.
- In the same example, set both kernels to **Vertical edge** and let the algorithm run. Why do the two kernels never become different?
- Set kernel 2 to **Horizontal edge** and run the algorithm. Which of the two kernels changes, and what does it turn into?

</TryThis>

---

## Two kernels: both edges

Switch the example to **Both edges (two kernels)**. The target is now the strength of vertical edges in both directions,
|Sobel x ⋆ image|: a stroke's left side and its right side should both light up. One kernel with ReLU cannot do this,
because ReLU keeps only one sign of the response. The vertical-edge kernel alone reaches an MSE of 0.85, about half of
the target's mean square (1.69), because it lights up only one side of each stroke. The best linear kernel (least squares) reaches
0.47, and a single kernel with ReLU gets no further than about 0.46 either.

So the network gets a second kernel. Each kernel's map goes through its own ReLU, and a second layer adds the two maps.
You edit both kernels. Kernel 1 starts as the vertical edge and kernel 2 as the identity (MSE 0.74). Flip the signs of the
vertical edge into kernel 2 and the output equals the target exactly: one kernel catches the edges from dark to bright,
the other those from bright to dark.

<Formula tex={String.raw`\text{out}(r, c) = \mathrm{ReLU}\bigl((K_1 \star X)(r, c)\bigr) + \mathrm{ReLU}\bigl((K_2 \star X)(r, c)\bigr)`} />

There is no closed form any more: the ReLU switches parts of each kernel's gradient off. **Algorithm** runs Adam on all
18 weights from your two kernels. From the default start, kernel 1 hardly moves and kernel 2 turns into the flipped edge
on its own. After 200 steps at learning rate 0.05 the MSE is 7·10⁻⁶. Start it from two identical kernels and it stays
stuck: both get the same gradient at every step, so they remain twins and never get below what one kernel can do, 0.85 for two
vertical edges and 0.46 for two identities. Real networks start every kernel at different random values for exactly this reason.

---

## The key formulas

With the kernel K and the image X, the feature map value at row r and column c is the sum over the window:

<Formula tex={String.raw`\text{map}(r, c) = \sum_{u=0}^{2} \sum_{v=0}^{2} K[u][v] \cdot X[r+u][c+v]`} />

ReLU and 2×2 max pooling then act on the map M:

<Formula tex={String.raw`\mathrm{ReLU}(z) = \max(0, z), \qquad \text{pool}(r, c) = \max_{u, v \in \{0, 1\}} M[2r+u][2c+v]`} />

The kernel is fitted by minimising the mean squared error between the feature maps and the target maps T over all
images and positions (N of them):

<Formula tex={String.raw`\mathrm{MSE}(K) = \frac{1}{N} \sum_{\text{images}} \sum_{r, c} \bigl(\text{map}(r, c) - T(r, c)\bigr)^2`} />

**Takeaway:** a kernel is a tiny, shared pattern detector. The same nine weights are tried at every position, so one
pattern is found wherever it appears. A CNN learns many such kernels from data and stacks layers of them, so that the
first layers find edges and later ones combine them into shapes. Several kernels side by side also cover what one
cannot: a pattern and its opposite, followed by ReLU, need one kernel each.

<MnistCredit />
