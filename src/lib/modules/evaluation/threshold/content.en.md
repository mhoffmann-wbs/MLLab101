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
possible threshold, the recall against the false positive rate; the **precision–recall curve** beside it shows precision
against recall. Choose a **goal** (F1, accuracy, Youden J or **cost**) and the scoreboard compares your threshold with
the best one for that goal. For the cost goal you set how many false alarms one missed defect is worth.

<Simulation />

Switch to **Algorithm**. It sweeps the threshold from "flag nothing" down to "flag everything". Each step lowers the threshold to the next lower score, so the parts with that score are flagged as well, and the ROC and precision–recall curves grow by one point. The small curve
on the right shows how your goal changes along the way. When the sweep is done, the best threshold for the goal is
marked.

<TryThis>

- Drag the threshold above every score (to 1.00). Accuracy is 80 %, which sounds fine, yet not a single defect is found. Why is 80 % what a model that never flags anything achieves?
- Set the threshold to 0.40, then to 0.70. Which of the four cells grows or shrinks, and what happens to precision and recall?
- Find the threshold that gives the highest F1 by hand, then compare with the scoreboard. How close did you get?
- Switch the goal from F1 to Youden J. Does the best threshold move, and in which direction? Look at the false alarms and missed defects it trades.
- The AUC stays the same however you move the threshold. What does it measure instead?
- Choose the goal **Cost**: a missed defect costs ten false alarms. The start threshold 0.50 is already the cheapest. Now move it to 0.57, the best threshold for F1. How much more do the mistakes cost, and why?
- Set the cost ratio to 1, then to 20. Where does the cheapest threshold go, and how many defects slip through at each?
- Compare the two curves near the top left. The ROC point barely moves when you flag five more good parts, the precision drops visibly. Which curve tells you more about your flags when defects are rare?

</TryThis>

---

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

---

## Unequal costs and the precision–recall curve

Often the two mistakes do not cost the same. A missed defect may reach a customer, a false alarm only costs a second
look. Give each mistake its price, c<sub>FP</sub> and c<sub>FN</sub>, and pick the threshold t with the lowest total
cost. The precision–recall curve has its own summary, the **average precision** (AP), a weighted mean of the precisions
along the curve (R<sub>n</sub> and P<sub>n</sub> are recall and precision at the n-th threshold):

<Formula tex={String.raw`\text{cost}(t) = c_{FP}\cdot FP(t) + c_{FN}\cdot FN(t), \qquad \text{AP} = \sum_n (R_n - R_{n-1})\,P_n`} />

With a missed defect worth ten false alarms, flagging nothing costs 200 (20 missed defects) and flagging everything 80
(80 false alarms). The cheapest threshold is 0.50: 5 false alarms and 1 missed defect, cost 15. The threshold with the
best F1, 0.57, misses 3 defects and costs 32, more than twice as much. At a ratio of 1 the cheapest threshold is 0.57
again; at 20 it drops to 0.41 and catches all 20 defects for 15 false alarms. If the scores were calibrated
probabilities, the theory would give the threshold directly: c<sub>FP</sub> / (c<sub>FP</sub> + c<sub>FN</sub>), 0.09
at a ratio of 10. These scores are not calibrated, so the search over the data finds a very different value.

The ROC curve divides false alarms by the 80 good parts, so a few extra alarms hardly move it. The precision–recall
curve divides them by the flagged parts, where they show at once. Its baseline is not the diagonal but the share of
defects, 0.20. The rarer the positive class, the more the precision–recall curve tells you that the ROC curve hides.
Here the AUC is 0.98 and the AP 0.92.

**Takeaway:** a model gives scores, you make decisions. The threshold moves you along the ROC curve and trades missed
defects against false alarms. Which trade is right depends on what each mistake costs, and accuracy alone hides it when
one class is rare. With explicit costs for each mistake, the best threshold is the cheapest one. Metrics like AUC and
AP judge the ranking, independent of any threshold, and AP is the more telling one when positives are rare.
