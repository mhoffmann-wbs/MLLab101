<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A quality model looks at 100 parts from a production line and gives each one a **defect score** between 0 and 1. A
score is not yet a decision. To act on it you have to pick a **threshold**: parts with a score at or above it are
flagged as defective and pulled from the line, all others pass. Where you put that threshold decides which mistakes you
make. A low threshold catches nearly every defect but flags many good parts (**false alarms**). A high threshold rarely
raises a false alarm but lets defects through (**missed defects**).

Every decision falls into one of four cells of the **confusion matrix**: a defect that was flagged (true positive, TP),
a good part that was flagged (false positive, FP), a good part that passed (true negative, TN) and a defect that passed
(false negative, FN). All the usual scores are ratios of these four counts. Two of them pull against each other:
**recall** (how many of the defects you find) and **precision** (how many of your flags are real defects).

In the **You** mode, drag the threshold line in the dot plot, or use the slider. The matrix and all scores update at
once, parts with a wrong decision get a ring, and the point on the **ROC curve** moves. The ROC curve shows, for every
possible threshold, the recall against the false positive rate. Choose a **goal** (F1, accuracy or Youden J) and the
scoreboard compares your threshold with the best one for that goal.

<Simulation />

Switch to **Algorithm**. It sweeps the threshold from "flag nothing" down to "flag everything". Each step lowers the threshold to the next lower score, so the parts with that score are flagged as well, and the ROC curve grows by one point. The small curve
on the right shows how your goal changes along the way. When the sweep is done, the best threshold for the goal is
marked.

<TryThis>

- Drag the threshold above every score (to 1.00). Accuracy is 80 %, which sounds fine, yet not a single defect is found. Why is 80 % what a model that never flags anything achieves?
- Set the threshold to 0.40, then to 0.70. Which of the four cells grows or shrinks, and what happens to precision and recall?
- Find the threshold that gives the highest F1 by hand, then compare with the scoreboard. How close did you get?
- Switch the goal from F1 to Youden J. Does the best threshold move, and in which direction? Look at the false alarms and missed defects it trades.
- The AUC stays the same however you move the threshold. What does it measure instead?

</TryThis>

## The scores

Each score answers a different question about the four counts:

<Formula tex={String.raw`\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad \text{FPR} = \frac{FP}{FP + TN}`} />

Precision asks "of the parts I flagged, how many are really defective?", recall asks "of the defective parts, how many did
I flag?" and the false positive rate asks "of the good parts, how many did I flag by mistake?". The **F1 score** is the
harmonic mean of precision and recall. It is only high when both are, and it ignores the true negatives:

<Formula tex={String.raw`F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}} = \frac{2\,TP}{2\,TP + FP + FN}, \qquad \text{accuracy} = \frac{TP + TN}{TP + FP + TN + FN}`} />

**Youden's J** is recall minus false positive rate: the height of the ROC point above the diagonal. The **AUC**, the area
under the ROC curve, summarises all thresholds at once. It is the probability that a randomly chosen defective part
gets a higher score than a randomly chosen good one: 1 is a perfect ranking, 0.5 is guessing.

**Takeaway:** a model gives scores, you make decisions. The threshold moves you along the ROC curve and trades missed
defects against false alarms. Which trade is right depends on what each mistake costs, and accuracy alone hides it when
one class is rare. Metrics like AUC judge the ranking, independent of any threshold.
