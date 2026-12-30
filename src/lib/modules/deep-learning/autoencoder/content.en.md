<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A handwritten digit is 196 numbers, one per pixel. An **autoencoder** squeezes those 196 numbers through a bottleneck of
just **two** and then has to rebuild the whole picture from them. It is trained on one task only: make the output
look like the input.

- The **encoder** reads the 196 pixels and answers with two numbers, the **code**.
- The **decoder** reads the two numbers and draws 196 pixels again.
- The error is how far the rebuilt picture is from the original: the mean squared error over the 196 pixels.

With only two numbers, the net has to decide what is worth keeping: which strokes tell a 1 from a 7, how slanted the
digit is. No labels are involved; the digit's class is never shown to the net. And the two numbers are coordinates, so
every digit becomes a **point on a map**. PCA also squeezes data through a small number of directions, but it only
uses straight lines. The autoencoder's layers have ReLUs, so its map may bend.

The data are the same 600 digits as in the other digit modules. The first 480 train the net, the last 120 are the test
set; the net here is 196 → 32 → 2 → 32 → 196, trained for 150 epochs with Adam (learning rate 0.003, batches of 32).
It trains by itself when the page has loaded, which takes a few seconds, on your device.

In the **You** mode you are the encoder. The decoder is already trained and fixed. Pick a target digit, then drag the
marker across the map until the decoder's picture matches the target as closely as you can. The scoreboard compares
your error with the trained encoder's error for this digit. Then press **Find the best code** and let gradient descent
move the code instead of you.

<Simulation />

In the **Algorithm** mode the network trains itself, and you replay it: at the start the map is a tiny blob with
all digits on top of each other and every reconstruction is a smudge. After about 10 epochs the ones have
moved away from the rest; at the end the zeros form a loose group of their own too, while most other classes still
overlap, because two numbers are not enough to separate everything. The test error settles near **0.04**.

---

## What you can read off it

The autoencoder's error on the 120 test digits is **0.0397** after 150 epochs. Two reference points: a model that
always draws the average digit has an error of 0.0524, and PCA with two components, which is the best you can do
with two straight-line directions, gets 0.0418. So the bend pays off, but only by about 5 %. The training error keeps
falling to 0.0334, but the test error is lowest at around epoch 70 (0.0375) and then drifts up to 0.0397, with a bump
at epoch 90: from there the net mostly learns the training digits.

The two methods are not equally good at every digit. The autoencoder rebuilds ones very well (0.010 against PCA's
0.021, half the error) and is also better on 6 (0.041 against 0.049). For zeros (0.045 against 0.044), 3, 5 and 8 it
is no better than PCA, and on the 8 it is worse (0.040 against 0.038). The hard classes for the autoencoder are the 2
(0.054) and the 5 (0.053). Two numbers are very little for a digit with so many ways to be written.

**Being the encoder.** For the first test digit, an 8, the encoder's code gives an error of 0.0546. A code found by
gradient descent from there (200 steps of size 2) gives 0.0407. Over all 120 test digits the best codes lower the mean
error from 0.0397 to 0.0337, and every single digit improves. The decoder is the same, only the code is chosen per digit.
So the encoder is not the best possible code: it is one function that had to learn a good guess for all digits at
once, and a guess that is good on average is rarely exactly right for a single one. This difference is called the
**amortisation gap**. It is also the price of speed: the encoder answers in one pass, the search needs 200.

<TryThis>

- Drag the marker into the space **between two clusters**. What does the decoder draw there? Compare it with what it draws on top of a cluster.
- Which test digit is the hardest to rebuild by hand? Step through a few with the arrows and compare your error with the encoder's.
- For test digit 1 (an 8), try to beat the encoder by hand, then press **Find the best code**. How much lower does the search get?
- Press **Find the best code** for several digits. Does the path always go the same way? Does it ever leave the clusters?
- In **Algorithm** mode, step through the first 25 epochs. When do the first clusters appear, and which classes separate first?
- In the bar chart at the end, which class does the autoencoder rebuild best, and for which classes is PCA as good or better?
- Look at the ten rebuilt digits at epoch 150. Which ones are unmistakable and which are the net's best guess?

</TryThis>

---

## The formulas

The encoder _f_<sub>enc</sub> turns the 196 pixels _x_ into the code _z_, and the decoder _f_<sub>dec</sub> turns the
code into a rebuilt picture:

<Formula tex={String.raw`z = f_{\text{enc}}(x) \in \mathbb{R}^2, \qquad \hat{x} = f_{\text{dec}}(z) \in \mathbb{R}^{196}`} />

Both are small networks (dense layer, ReLU, dense layer). Training minimises the mean squared error between the
picture and its reconstruction:

<Formula tex={String.raw`L = \frac{1}{196}\,\lVert x - \hat{x} \rVert^2 = \frac{1}{196}\sum_{j=1}^{196}\bigl(x_j - \hat{x}_j\bigr)^2`} />

averaged over the training digits. If the layers were **linear** (no ReLU), the best two-number autoencoder would
span the same plane as the first two principal components of PCA; only the ReLUs let the map bend. The best code for
one digit, with the decoder fixed, is

<Formula tex={String.raw`z^{*} = \arg\min_{z}\; \lVert x - f_{\text{dec}}(z) \rVert^{2}, \qquad z \leftarrow z - \eta\,\nabla_z L`} />

found by gradient descent on _z_ itself (here with step size η = 2 and 200 steps, starting at the encoder's code). The
gradient flows through the decoder by the same backpropagation that trains the weights, only now it stops at _z_.

**Takeaway:** an autoencoder learns its own compression: two numbers per digit, found without any labels, and better
than the best straight lines. The encoder is a fast, average guess; the best code for one digit can still be better.
In practice you will meet this idea as the **variational autoencoder**, which makes the empty regions of the map
meaningful, so that you can draw new digits by picking a point.

<MnistCredit />
