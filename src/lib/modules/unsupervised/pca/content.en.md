<script>
	import Simulation from './Simulation.svelte';
	import Reconstruction from './Reconstruction.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Tall people tend to have a long arm span. Height and arm span go together, so most of what makes two people differ is
one thing: their **overall size**. **Principal component analysis** (PCA) finds such directions automatically. It looks
for the direction along which the data varies most, then for the next one at right angles to it, and so on. These
directions are the **principal components**. If you keep only the first few, you compress the data and lose little.

Both features below are in centimetres, so they are on the same scale and nothing needs to be standardised first. With
features in different units (say, centimetres and kilograms) you would rescale them first, because PCA would otherwise
follow whichever feature has the largest numbers.

In the **You** mode, a line runs through the average person. Drag its handle to rotate it. Every person gets a
perpendicular dashed line down to the axis, and the dot where it lands is that person's **projection**. The more the
projections spread out along the axis, the more of the data's variance your axis keeps. Both axes of the plot use the
same scale, so the right angles you see are real right angles.

<Simulation />

Switch to **Algorithm** and press the button. The algorithm does what you did, but systematically: it sweeps an axis
from 0° to 180° and measures the variance along it at every angle. The curve in the small chart is that measurement. It
is a sinusoid, with its maximum at the first component (**PC1**) and its minimum at the second (**PC2**), exactly 90°
further. At the end, the two components appear as arrows from the mean, each as long as twice its standard deviation.
(Real implementations skip the sweep and read both directions off the covariance matrix in one step.)

<TryThis>

- In the **You** mode, find the best angle by hand. How close does your share of variance get to PC1's?
- Look for the worst angle. What share of the variance does it keep, and why is it exactly PC2's direction?
- Run the sweep and watch the dot on the curve. Where does the curve change slowest, and what does that mean for how precisely you must aim?
- In the digit example below, how many components do you need to keep 90 % of the variance? Compare that with 64 pixels.
- Look at the first components as images. What do they seem to detect? Then think about why PCA subtracts the mean first: what would the first component describe if you did not?

</TryThis>

## Compressing digits

Now the same idea in 64 dimensions. Each handwritten digit is an 8×8 image, so a list of 64 pixel values. PCA finds 64
directions in this space, again ordered by how much variance they capture. Describing an image by its coordinates on
only the first **k** components stores _k_ numbers instead of 64. To see what is lost, rebuild the image from those
_k_ numbers and compare it with the original.

Drag **k** from 1 upwards. With one component, every digit is a blurry version of the same average shape, brighter or
darker. With a handful, the digits become recognisable. The chart shows how much of the variance the first k components
keep, and the small images show the components themselves: each one is a pattern of pixels that gets added to the
average image, with blue pixels weighted positively and orange ones negatively.

<Reconstruction />

## The key formulas

PCA works on the **covariance matrix** of the centred data (n rows, p features, mean μ):

<Formula tex={String.raw`\Sigma = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \mu)(x_i - \mu)^{\top}`} />

The first component is the unit direction with the largest variance of the projected data, and it is an eigenvector of
Σ:

<Formula tex={String.raw`w_1 = \arg\max_{\lVert w\rVert = 1} \operatorname{Var}(Xw) = \arg\max_{\lVert w\rVert = 1} w^{\top}\Sigma\, w`} />

All components are the eigenvectors of Σ, ordered by their eigenvalues λ₁ ≥ λ₂ ≥ …, and an eigenvalue is the variance
along its component. The share of variance of component j is

<Formula tex={String.raw`\text{explained variance ratio}_j = \frac{\lambda_j}{\sum_{m} \lambda_m}`} />

With z_j = w_jᵀ(x − μ) as the coordinates, an image rebuilt from the first k components is

<Formula tex={String.raw`\hat{x} = \mu + \sum_{j=1}^{k} z_j\, w_j`} />

**Takeaway:** PCA rotates the data so that the first axes carry as much variance as possible. You can find the first
axis by turning a line until the projections spread out the most; the algorithm finds all of them at once. Keep the
first k and you get a compact description that loses little, as long as the features move together.
