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
probable the catch is under your clouds, so higher is better.

<Simulation />

Then switch to **Algorithm**. It starts from _your_ ellipses and runs **EM** (expectation-maximisation). Each round has
two steps. In the E-step every fish gets a probability for each cloud under the current ellipses. In the M-step every
cloud is refitted from the fish it is responsible for, each fish counting as much as its probability. The score never
goes down, and the ellipses slide to the species.

<TryThis>

- In the **You** mode, tilt each ellipse along its cloud. How much does the score gain from tilt alone, before you change any size?
- Can you beat the algorithm's score? Compare your best with the fitted mixture. How close do you get by eye?
- Put two ellipses on one species and one on the rest, then run **Algorithm**. Does EM move the spare ellipse to the species you left out?
- Use the fish slider (or hover over a fish) to find one that is almost 50/50. Where does it sit relative to the two ellipses?
- Compare with k-means: it draws a sharp border between two groups. Which fish would a hard border get wrong with confidence, and which does the mixture mark as uncertain?

</TryThis>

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

EM finds a _local_ optimum, so the start matters, and so does the number of clouds k. This module fixes k = 3. Models
such as BIC compare different k; here you can already see that more clouds always fit better, but not always usefully.

**Takeaway:** a Gaussian mixture is k-means with shape and shares, and with probabilities instead of labels. You
describe the clouds by hand, and EM improves them by alternating between guessing who belongs where and refitting each
cloud to its members.
