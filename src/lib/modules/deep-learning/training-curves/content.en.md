<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A network with a few hundred weights can bend its decision boundary almost anywhere. That is its strength and its
trap: given only 60 examples, it will first learn the broad pattern and then, if you let it, the accidents of those
60 examples. The way to see this happen is to hold some data back. The **training loss** is measured on the spots
the network learns from; the **validation loss** is measured on spots it never trains on. Plotted against the
**epoch** (one pass over the training data), the two lines tell you when learning turns into memorising.

The example is a mudflat. Each spot has a position along the shore and inland, and is either flooded at high tide
or dry. The true high-water line wiggles (the dashed line on the map), but it is not sharp: spots near it go either
way. That is noise the network can never predict, only memorise.

In the **You** mode, press **Train** and watch both curves. The training loss keeps falling. The validation loss
falls too, and then stops falling. Press **Stop here** at the epoch where you would stop the run, and the scoreboard
compares your validation loss with the one early stopping would have kept.

<Simulation />

In the **Algorithm** mode, nobody watches the curve. **Early stopping** does the watching: after every epoch it
asks whether the validation loss beat the best one so far. If it did, that epoch's weights become the ones to keep.
If it did not, a counter grows, and when the counter reaches the **patience** the run ends and the best weights are
restored. The grid shows the same rule on all twelve combinations of learning rate and batch size.

<TryThis>

- In **You** mode with the default settings, stop at the epoch where you think the validation loss is lowest. How close does your stop come to the kept epoch?
- Keep training past your best epoch. What do the training loss and the validation loss do, and what does the map look like at epoch 300 compared with epoch 60?
- Switch the map to the validation spots at epoch 300. Which spots does the network get wrong that it got right earlier?
- In **Algorithm** mode, set the patience to 1 and then to 50. Which setting stops too early, which one too late, and what does each cost?
- Set the learning rate to 0.01 with batch size 5. How many epochs does the validation loss improve for, and where does it end after 300 epochs?
- Set the learning rate to 0.0003 with batch size 60. Does early stopping ever fire, and why does a slow run need a different patience from a fast one?
- Look at the grid. Why does the kept epoch change so much between cells, while the best validation loss changes much less?

</TryThis>

---

## What the curves show

With the default settings (learning rate 0.001, batch size 20) the validation loss reaches its lowest value, 0.445,
at epoch 60. Early stopping with a patience of 20 notices at epoch 80 that nothing has beaten it for 20 epochs, ends
the run and keeps the weights of epoch 60. Had the run gone on to epoch 300, the training loss would have dropped to
0.26 while the validation loss would have climbed to 0.60: the network has then learned the noise of the 60 training
spots.

A bigger learning rate or a smaller batch makes every epoch a larger move, so the whole story happens earlier. With a
learning rate of 0.01 and batch size 5, the best epoch is 3 and the validation loss ends at 3.27, far above its
minimum. With a learning rate of 0.0003 and batch size 60, the validation loss is still falling at epoch 300 and early
stopping never fires. So the useful number of epochs is not a constant of the problem, it depends on how fast you
move through it.

---

## The rule

Write _v_ for the validation loss after epoch _e_ and _p_ for the patience. Early stopping keeps the epoch with the
lowest validation loss up to the stop, and stops at the first epoch that is _p_ epochs behind it:

<Formula tex={String.raw`e^{*} = \arg\min_{e \le e_{\text{stop}}} v_e, \qquad e_{\text{stop}} = \min\{\, e : e - e^{*} \ge p \,\}`} />

This is Keras' `EarlyStopping(monitor="val_loss", patience=p, restore_best_weights=True)`.

Two cautions. The validation loss you stopped on is no longer an honest estimate of how well the network will do on
new data, because you picked the epoch that looked best on it; keep a third set for the final score. And with only 200
validation spots the curve is itself noisy, which is why a patience of a few epochs is rarely enough.

**Takeaway:** the training loss only tells you how well the network remembers; the validation loss tells you how well
it learned. Stop where the validation loss is lowest, and let a patience counter find that point so that you do not
have to watch.
