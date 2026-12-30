<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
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
follow whichever feature has the largest numbers. The second example, **Different units**, shows what goes wrong. In the third, **Your own cloud**, you set the
correlation and the spreads yourself.

In the **You** mode, a line runs through the average person. Drag its handle to rotate it. The dots on the line
are the people's **projections**: where each person lands if you drop a perpendicular onto the axis. Hover over the
axis, or drag it, to see those perpendiculars as dashed lines. The more the
projections spread out along the axis, the more of the data's variance your axis keeps. Both axes of the plot use the
same scale, so the right angles you see are real right angles.

The axis starts flat, at 0°. That is no PCA at all: each projection is just the person's height, and the variance along
the axis is the variance of height. The grey line at right angles is the second axis of the rotated picture, with its own projections in grey, and
at 0° it is arm span. The two strips under the plot show the projections onto each axis side by side. Hover over the grey
axis, or its strip, to drop the people onto that one instead. However you turn the pair, the two variances add up to
the same total; rotating only moves spread from one axis to the other. PCA turns them so that the first one gets as
much as possible.

<Simulation />

Switch to **Algorithm** and press the button. The algorithm does what you did, but systematically: it sweeps an axis
from 0° to 180° and measures the variance along it at every angle. The curve in the small chart is that measurement. It
is a sinusoid, with its maximum at the first component (**PC1**) and its minimum at the second (**PC2**), exactly 90°
further. At the end, the two components appear as arrows from the mean, each as long as twice its standard deviation.
(Real implementations skip the sweep and read both directions off the covariance matrix in one step.)

## Different units

In the example **Different units**, the 40 people come with their height and their weight. Height and weight go together
too (the correlation is 0.66), but the two features have different units, and PCA has no idea what a unit is. It only
sees numbers, and the variance of numbers depends on the unit you write them in.

Switch the units and watch the plot. It keeps the same scale on both axes, because that is how PCA measures distances:

- **m, kg:** the heights vary by about 0.08, the weights by about 10 (standard deviations). The cloud is a vertical stripe, and PC1
  points almost straight up (89.7°). It is simply weight. It keeps 100.0 % of the variance, which sounds perfect, but
  of height it keeps only the part that weight happens to predict (43 %).
- **mm, kg:** now the heights vary by about 77 and PC1 lies almost flat (4.8°). It is height, and weight is what gets
  lost.
- **cm, kg:** something in between (54.5°), for no better reason than that centimetres and kilograms happen to give
  numbers of a similar size.

The people did not change, only how their heights were written down. A method whose answer depends on that is
answering a question about the units, not about the people. **Standardising** fixes this. After subtracting each
feature's mean and dividing by its standard deviation, both features have variance 1, and PC1 is at 45°. It keeps
83 % of each feature. (With two standardised features PC1 is always at 45° or 135°; with more features the
directions start to say something.)

So: when features are in different units, standardise before PCA. In scikit-learn that is
`make_pipeline(StandardScaler(), PCA())`. Only when all features share one unit and their spreads mean something, as with
the pixels below, is PCA on the raw values the right choice.

## Your own cloud

How much PCA gains depends on the shape of the cloud. In the example **Your own cloud** you set it with two sliders: the
correlation ρ between x₁ and x₂, and how much x₂ spreads compared with x₁. Both features are in the same unit, so the
total variance is simply 1 + σ₂². The points stay the same 40; the sliders only stretch and shear them, so you can
compare settings directly.

- **Equal spreads, ρ = 0.8** (the start): PC1 lies at 45° and keeps 90 %. With equal spreads, PC1 is always at 45°
  (135° for negative ρ) and keeps (1 + |ρ|)/2: 65 % at ρ = 0.3, 97.5 % at ρ = 0.95.
- **Equal spreads, ρ = 0**: every axis keeps 50 %. The curve in Algorithm mode is flat, and both strips are equally
  wide at every angle. There is no direction to find, and PCA cannot compress anything.
- **ρ = 0, σ₂ = 0.5**: PC1 stays at 0°, which is x₁ itself, and keeps 1/(1 + 0.25) = 80 %. Without correlation, PCA
  does not rotate at all; it only sorts the features by spread.
- **ρ = 0.5, σ₂ = 0.5**: both effects at once. PC1 tilts only to 16.8° and keeps 86 %.
- **ρ = ±1**: every point lies on one line. PC1 lies along it and keeps 100 %, PC2 keeps nothing, whatever σ₂ is.
  The two features are really one, and PCA replaces them by a single number without losing anything.

So PCA pays off when features move together (|ρ| large) or when their spreads differ a lot. When neither is true, it
has nothing to work with.

<TryThis>

- At 0° both strips are about equally wide. Rotate the axis and watch them: which one grows, which one shrinks, and what stays the same?
- In the **You** mode, find the best angle by hand. How close does your share of variance get to PC1's?
- Look for the worst angle. What share of the variance does it keep, and why is it exactly PC2's direction?
- Run the sweep and watch the dot on the curve. Where does the curve change slowest, and what does that mean for how precisely you must aim?
- In **Different units**, set the units to m, kg and rotate your axis by hand. How far can you tilt it away from straight up before you lose much? What does that tell you about the role height plays?
- Run the sweep once and compare the table for all four choices of units. Which choice treats both features fairly, and what does PC1 keep of each?
- In **Your own cloud**, set ρ = 0 and an equal spread. Rotate your axis: why do the two strips never change? Then raise ρ step by step and watch the gap between the strips open.
- Still there, find two different settings in which PC1 keeps about 90 %: one with equal spreads and one without correlation. How do the pictures differ?
- In the digit example below, how many components do you need to keep 90 % of the variance? Compare that with 196 pixels.
- Look at the first components as images. What do they seem to detect? Then think about why PCA subtracts the mean first: what would the first component describe if you did not?

</TryThis>

## Compressing digits

Now the same idea in 196 dimensions. Each handwritten digit is a 14×14 image, so a list of 196 pixel values. PCA finds 196
directions in this space, again ordered by how much variance they capture. Describing an image by its coordinates on
only the first **k** components stores _k_ numbers instead of 196. To see what is lost, rebuild the image from those
_k_ numbers and compare it with the original.

Drag **k** from 1 upwards. With one component, every digit is a blurry version of the same average shape, brighter or
darker. With a few dozen, the digits become recognisable. The chart shows how much of the variance the first k components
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

<MnistCredit />
