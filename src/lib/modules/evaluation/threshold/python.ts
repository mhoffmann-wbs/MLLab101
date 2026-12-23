import type { Inspection } from '#lib/data/inspections.ts';

export interface Params {
	parts: Inspection[];
	/** Your threshold: a part is flagged when its score is at least this high. */
	threshold: number;
	goal: 'f1' | 'accuracy' | 'youden' | 'cost';
	/** How many false alarms one missed defect costs (cost goal). */
	costRatio: number;
}

const goalCode = (goal: Params['goal'], k: number) =>
	goal === 'cost'
		? `fp + ${k} * fn  # cost: 1 per false alarm, ${k} per missed defect (lower is better)`
		: goalCodes[goal];

const goalNames = { f1: 'F1', accuracy: 'accuracy', youden: 'Youden J', cost: 'cost' };

const goalCodes = {
	f1: 'f1_score(y, pred, zero_division=0)',
	accuracy: 'accuracy_score(y, pred)',
	youden: 'tp / (tp + fn) - fp / (fp + tn)  # Youden J = recall - false positive rate'
};

export const python = ({ parts, threshold, goal, costRatio }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)

# The 100 parts shown above: defect score from the quality model, and whether the part really was defective
scores = np.array([
${chunks(parts.map((p) => p.score))}
])
y = np.array([
${chunks(parts.map((p) => p.label))}
])

# Your threshold: flag a part when score >= threshold
threshold = ${Number(threshold.toFixed(2))}
pred = (scores >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
print(f"TP={tp}  FP={fp}  TN={tn}  FN={fn}")
print(f"accuracy  = {accuracy_score(y, pred):.3f}")
print(f"precision = {precision_score(y, pred, zero_division=0):.3f}")
print(f"recall    = {recall_score(y, pred, zero_division=0):.3f}")
print(f"F1        = {f1_score(y, pred, zero_division=0):.3f}")
print(f"false positive rate = {fp / (fp + tn):.3f}")

# ROC and precision-recall curves, AUC and AP do not depend on the threshold
fpr, tpr, _ = roc_curve(y, scores)
prec, rec, _ = precision_recall_curve(y, scores)
print(f"AUC = {roc_auc_score(y, scores):.3f}, AP = {average_precision_score(y, scores):.3f}")

# The best threshold for your goal: try every distinct score (and "flag nothing")
def goal_value(t):
    pred = (scores >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return ${goalCode(goal, costRatio)}

candidates = np.r_[np.inf, np.unique(scores)[::-1]]
values = [goal_value(t) for t in candidates]
pick = ${goal === 'cost' ? 'np.argmin' : 'np.argmax'}  # on ties: the highest threshold
best = candidates[int(pick(values))]
print(f"best threshold for ${goalNames[goal]}: {best} (value {values[int(pick(values))]:.3f}); yours: {goal_value(threshold):.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
ax1.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_score(y, scores):.2f})")
ax1.plot([0, 1], [0, 1], "k--", label="guessing")
ax1.scatter([fp / (fp + tn)], [tp / (tp + fn)], color="g", zorder=3, label=f"your threshold {threshold}")
ax1.set(xlabel="false positive rate", ylabel="recall (true positive rate)")
ax1.legend()
ax2.plot(rec, prec, label=f"precision-recall (AP = {average_precision_score(y, scores):.2f})")
ax2.axhline(y.mean(), color="k", linestyle="--", label="guessing (share of defects)")
ax2.scatter([tp / (tp + fn)], [tp / (tp + fp) if tp + fp else 1], color="g", zorder=3, label=f"your threshold {threshold}")
ax2.set(xlabel="recall", ylabel="precision")
ax2.legend()
plt.show()
`;

/** Numbers in rows of ten, indented like the rest of the snippet. */
function chunks(v: number[]): string {
	const rows: string[] = [];
	for (let i = 0; i < v.length; i += 10) rows.push('    ' + v.slice(i, i + 10).join(', ') + ',');
	return rows.join('\n');
}
