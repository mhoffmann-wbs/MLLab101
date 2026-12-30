<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

The last module stopped an overfitting network by watching the validation loss. That works, but it throws away
everything the network learns after the stop. The alternative is to make memorising harder, so that you can train
for the full number of epochs and still end up with a network that generalises.

Here the network is a little bigger (two hidden layers of 32 units) and learns a bit faster. Trained for 300 epochs
on the 60 tidal-flat spots with no help, it reaches a training loss of 0.20, but its validation loss, which was as
low as 0.449 at epoch 17, has climbed to 1.02. It has learned the noise: a boundary that twists around every single
spot, and logits so large that every wrong guess is made with great confidence.

Two ideas make that harder:

- **Weight decay** punishes large weights. A boundary that swerves around single spots needs large weights, so the
  penalty pulls the network towards smoother, smaller solutions.
- **Dropout** switches off a random share _p_ of the hidden units in every training step. No unit can rely on a
  particular other unit being there, so the network has to spread what it knows over many units instead of
  building a delicate chain that fits the noise.

In the **You** mode, choose a weight decay λ and a dropout rate _p_ (20 combinations in all) and press **Train**.
Nothing stops the run: it always goes on for 300 epochs, and your score is the validation loss at the end.
Beneath the charts, **Who is switched off** shows which of the 32 + 32 hidden units dropout removed in the last
update (hollow dots), and the readout shows how large the weights are. Drag the epoch slider to look at any earlier
epoch, also on the map.

<Simulation />

In the **Algorithm** mode, a grid search tries all 20 pairs of λ and _p_, trains each for 300 epochs and picks the
pair with the lowest final validation loss. It runs in a background thread, so you can watch the heatmap fill in
while the page stays usable. Press a cell to look at that run's curves and map.

<TryThis>

- Train with λ = 0 and _p_ = 0. Where is the validation loss lowest, and what is it at epoch 300? Look at the map at both epochs.
- Keep λ = 0 and raise _p_ to 0.6. Where does the lowest validation loss move to, and does the validation loss still end up high?
- Keep _p_ = 0 and try each λ. What happens to the gap between the dashed and the solid curve, and to Σ W² in the readout?
- Set λ = 0.1. Which curves are now too high, and what does the map look like? Then try _p_ = 0.6 with it.
- Compare λ = 0.03 with _p_ = 0 and with _p_ = 0.2. Do you see a difference in the end result, or only in the shape of the curves?
- With _p_ above 0, scrub through the epochs. How many units are switched off, and does the set change from epoch to epoch?
- In **Algorithm** mode, read the heatmap along a row and along a column. Which of the two knobs changes the final validation loss more?

</TryThis>

---

## What the grid shows

The heatmap in **Algorithm** mode holds all 20 results: the validation loss after epoch 300, with the training loss under it.

Read it row by row. With **no weight decay**, dropout alone does little for the final loss. It does delay the
overfitting: the lowest validation loss moves from epoch 17 (without dropout) to epoch 47 (with _p_ = 0.6). But
nothing stops the weights from growing, so the validation loss still climbs, and it ends at 0.87 or worse. (With
_p_ = 0.2 it even ends higher than without dropout, 1.34: dropout is noise too, and with a few spots it is not
always kind.)

**Weight decay** does the heavy lifting. Σ W², the sum of the squared weights, falls from 155 without it to 7.8 at
λ = 0.03, and the validation loss falls with it, from 1.02 to 0.45. The training loss rises from 0.20 to 0.36: the
network can no longer memorise the training spots, which is exactly the point. The gap between the two shrinks
from 0.82 to 0.09.

Too much is as bad as too little. At λ = 0.1 the training loss itself stays at 0.46: the network **underfits**. With
dropout 0.6 on top, the weights are pulled all the way to zero, the loss sits at 0.693 (guessing 50 : 50) and the
validation accuracy is 44 %.

**Together**, λ = 0.03 and _p_ = 0.2 give the lowest final validation loss, 0.439, and the weights are small enough that
it hardly matters when you stop: the lowest value of any epoch is 0.435, at epoch 254. That is about what early
stopping reached in the last module (0.445, with a slightly smaller network), but without needing to watch the
curve. Take small differences between cells with a grain of salt: 200 validation spots are few, and you picked the
best of 20 cells on them, so 0.439 is a little optimistic as an estimate for new data.

---

## The formulas

**Weight decay** adds a penalty to the loss. With _L_ the loss on the training data and λ the strength:

<Formula tex={String.raw`L_{\text{pen}}(w) = L(w) + \tfrac{1}{2}\,\lambda \sum_j w_j^{2}`} />

Its gradient is λ _w_, so a gradient step with learning rate η becomes

<Formula tex={String.raw`w \leftarrow w - \eta\left(\frac{\partial L}{\partial w} + \lambda w\right) = (1-\eta\lambda)\,w - \eta\,\frac{\partial L}{\partial w}`} />

Every step first shrinks each weight by the factor 1 − ηλ ("decays" it), and then takes the usual step. A weight
only stays large if the data keeps pushing it there. (Adam rescales the gradient before it uses it, so there the
shrinkage is not exactly this factor, but the penalty is the same.) The app penalises the weights of the dense
layers, not the biases.

**Dropout** multiplies the output _h_ of a hidden layer by a random mask in every training step:

<Formula tex={String.raw`\tilde h = \frac{m \odot h}{1-p}, \qquad m_i \sim \text{Bernoulli}(1-p)`} />

Each _m_<sub>i</sub> is 1 (unit stays) with probability 1 − _p_ and 0 (unit is off) otherwise. Dividing by 1 − _p_
keeps the average size of the signal unchanged ("inverted" dropout). At evaluation time there is no mask: the full
network is used, which is why the curves in the app, and the scores, are computed with dropout off.

Weight decay is the penalty you met in **ridge regression**, here on a network's weights instead of a line's
coefficients, and in both places it trades a little fit on the training data for smaller weights and a steadier
model. It also does what early stopping does by other means: early stopping keeps the weights from travelling far
from their small start by stopping, weight decay by pulling them back. The two combine well.

**Takeaway:** a network that can memorise will memorise. Weight decay keeps its weights, and so its boundary, small
and smooth; dropout stops units from relying on each other. Used together and tuned on a validation set, they let
you train for a fixed number of epochs without watching the validation curve.
