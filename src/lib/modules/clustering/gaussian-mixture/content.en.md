<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A lake holds fish of three species, but nobody wrote the species down: you only have each fish's length and weight.
K-means would give every fish to exactly one centre and treat each group as a round blob. A **Gaussian mixture** is
more careful. It says each fish was drawn from one of k bell-shaped clouds, and every cloud has its own centre, its own
spread, its own tilt (longer fish are heavier) and its own share of the catch. In return, every fish gets a
_probability_ for each cloud instead of a single label. That is called a **soft assignment**.

In the **You** mode, three ellipses sit at poor positions. Each ellipse is a cloud: the solid line marks one standard
deviation, the dashed line two. Drag the centre handle to move a cloud, the handle at the end of the long axis to
stretch and turn it, and the handle at the end of the short axis to set its width. Fish are coloured by the cloud most
responsible for them, and fish that two clouds share look faint. The score is the **mean log-likelihood** per fish: how
probable the catch is under your clouds, so higher is better. The second example, **How many species?**, leaves the
fitting to EM and asks you for the number of clouds and their shape.

<Simulation />

Then switch to **Algorithm**. It starts from _your_ ellipses and runs **EM** (expectation-maximisation). Each round has
two steps. In the E-step every fish gets a probability for each cloud under the current ellipses. In the M-step every
cloud is refitted from the fish it is responsible for, each fish counting as much as its probability. The score never
goes down, and the ellipses slide to the species.

---

## How many clouds, and which shape?

In the example **How many species?**, a survey has measured 125 fish in a river. Nobody tells you how many species
there are. EM fits whatever you ask for, so your two choices are the number of clouds k and their **covariance type**,
the shape a cloud may take:

- **spherical**: a circle, one spread per cloud;
- **diag**: an ellipse along the axes, with its own spread in length and in weight, but no tilt;
- **tied**: one tilted ellipse that all clouds share;
- **full**: every cloud gets its own size, width and tilt.

More clouds and freer shapes always fit better, so the log-likelihood alone would always ask for more. The **BIC**
(Bayesian information criterion) adds a charge for every parameter: twice the negative log-likelihood (the misfit) plus
the number of parameters times ln n. Lower is better. Four full clouds have 23 parameters: 8 for the centres, 3 for
the shares (the fourth follows) and 12 for the covariances. Their BIC is 1247.0 + 23 · ln 125 = 1247.0 + 111.1 =
1358.0, the lowest of all 24 choices, and the four clouds are exactly the four species.

- A fifth full cloud lowers the misfit by only 11.6 but costs 28.9 more, so its BIC rises to 1375.4. Three clouds have
  to merge two species, and the misfit jumps by 46.9 while the charge falls by only 29 (1376.0).
- Three of the species are slim: weight rises steeply with length, so their clouds are tilted. **spherical** and
  **diag** cannot tilt and imitate each tilted cloud with a row of round ones. Their BIC is still falling at k = 6
  (1467.5 and 1487.3). Six circles have exactly as many parameters as four full clouds, 23, but a misfit of 1356.4
  instead of 1247.0.
- **tied** gives every cloud the same ellipse. That cannot be the round, deep-bodied fourth species and the slim
  ones at once, and it keeps asking for more clouds too (about 1400 at k = 6).

**Algorithm** fits all 24 choices, one shape after the other, and picks the lowest BIC. BIC knows nothing about
species. It only asks which mixture explains the data best per parameter, and here that happens to be the species.

<TryThis>

- In the **You** mode, tilt each ellipse along its cloud. How much does the score gain from tilt alone, before you change any size?
- Can you beat the algorithm's score? Compare your best with the fitted mixture. How close do you get by eye?
- Put two ellipses on one species and one on the rest, then run **Algorithm**. Does EM move the spare ellipse to the species you left out?
- Use the fish slider (or hover over a fish) to find one that is almost 50/50. Where does it sit relative to the two ellipses?
- Compare with k-means: it draws a sharp border between two groups. Which fish would a hard border get wrong with confidence, and which does the mixture mark as uncertain?
- In **How many species?**, start with **spherical** and raise k. Where do the circles end up on a tilted species, and when does BIC stop falling?
- Find the lowest BIC by hand before you run **Algorithm**. How many choices did you need?
- Compare **spherical** with k = 6 and **full** with k = 4: both have 23 parameters. Which term of the BIC makes the difference?

</TryThis>

---

## Mixture density and EM

The model gives every fish **x** a density that is a weighted sum of k Gaussians, with weights π<sub>k</sub> that are
non-negative and sum to 1:

<Formula tex={String.raw`p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)`} />

The E-step computes the responsibility of cloud k for fish i, the probability that the fish came from that cloud:

<Formula tex={String.raw`\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}`} />

The M-step refits each cloud with N<sub>k</sub> = Σ<sub>i</sub> γ<sub>ik</sub> as its soft count:

<Formula tex={String.raw`\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k}\sum_i \gamma_{ik}\, x_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_i \gamma_{ik}\,(x_i-\mu_k)(x_i-\mu_k)^{\top}`} />

The score you have been tuning is the mean log-likelihood, which EM never decreases:

<Formula tex={String.raw`\frac{1}{n}\sum_{i=1}^{n} \log p(x_i)`} />

EM finds a _local_ optimum, so the start matters, and so does the number of clouds k. To choose k and the shape, BIC
adds a charge for the p free parameters of the mixture to the misfit, with n the number of points:

<Formula tex={String.raw`\text{BIC} = -2 \sum_{i=1}^{n} \log p(x_i) + p \cdot \ln n`} />

With d features and k clouds, a full mixture has k·d centre values, k − 1 shares and k·d(d+1)/2 covariance values;
spherical needs one value per cloud instead, diag d per cloud and tied d(d+1)/2 in total.

**Takeaway:** a Gaussian mixture is k-means with shape and shares, and with probabilities instead of labels. You
describe the clouds by hand, and EM improves them by alternating between guessing who belongs where and refitting each
cloud to its members. The number of clouds and their shape are your choice, and BIC weighs how much better each
extra parameter has to fit.
