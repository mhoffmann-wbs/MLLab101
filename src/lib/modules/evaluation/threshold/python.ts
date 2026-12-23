import type { Inspection } from '#lib/data/inspections.ts';

export interface Params {
	parts: Inspection[];
	/** Your threshold: a part is flagged when its score is at least this high. */
	threshold: number;
	goal: 'f1' | 'accuracy' | 'youden';
}

const goalCode = {
	f1: 'f1_score(y, pred, zero_division=0)',
	accuracy: 'accuracy_score(y, pred)',
	youden: 'tp / (tp + fn) - fp / (fp + tn)  # Youden J = recall - false positive rate'
};

export const python = ({ parts, threshold, goal }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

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

# ROC curve and AUC do not depend on the threshold
fpr, tpr, thresholds = roc_curve(y, scores)
print(f"AUC = {roc_auc_score(y, scores):.3f}")

# The best threshold for your goal: try every distinct score (and "flag nothing")
def goal_value(t):
    pred = (scores >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return ${goalCode[goal]}

candidates = np.r_[np.inf, np.unique(scores)[::-1]]
values = [goal_value(t) for t in candidates]
best = candidates[int(np.argmax(values))]  # on ties: the highest threshold
print(f"best threshold for ${goal === 'f1' ? 'F1' : goal === 'accuracy' ? 'accuracy' : 'Youden J'}: {best} (value {max(values):.3f}); yours: {goal_value(threshold):.3f}")

plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc_score(y, scores):.2f})")
plt.plot([0, 1], [0, 1], "k--", label="guessing")
plt.scatter([fp / (fp + tn)], [tp / (tp + fn)], color="g", zorder=3, label=f"your threshold {threshold}")
plt.xlabel("false positive rate")
plt.ylabel("recall (true positive rate)")
plt.legend()
plt.show()
`;

/** Numbers in rows of ten, indented like the rest of the snippet. */
function chunks(v: number[]): string {
	const rows: string[] = [];
	for (let i = 0; i < v.length; i += 10) rows.push('    ' + v.slice(i, i + 10).join(', ') + ',');
	return rows.join('\n');
}
