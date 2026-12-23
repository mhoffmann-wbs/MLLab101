import type { LabeledPoint } from '#lib/ml/types.ts';

export interface Params {
	/** Vocabulary in the current language. */
	vocab: string[];
	/** Training count matrix (messages × words) and labels (1 = spam). */
	counts: number[][];
	labels: number[];
	alpha: number;
	/** The message shown above, as counts over the vocabulary. */
	message: number[];
}

export const python = ({ vocab, counts, labels, alpha, message }: Params) => `import numpy as np
from sklearn.naive_bayes import MultinomialNB

# The vocabulary and the training messages shown above, as word counts (one row per message)
vocab = [${vocab.map((w) => `"${w}"`).join(', ')}]
X = np.array([
${counts.map((r) => `    [${r.join(', ')}]`).join(',\n')}
])
y = np.array([${labels.join(', ')}])  # 1 = spam, 0 = not spam

alpha = ${alpha}  # Laplace smoothing
model = MultinomialNB(alpha=alpha).fit(X, y)

print("prior P(spam) =", round(float(np.exp(model.class_log_prior_[1])), 3))
print(f"{'word':12s} P(word | spam)  P(word | not spam)")
p_not, p_spam = np.exp(model.feature_log_prob_)
for word, ps, pn in zip(vocab, p_spam, p_not):
    print(f"{word:12s} {ps:13.3f}  {pn:17.3f}")

# The message: its word counts, then the posterior
message = np.array([[${message.join(', ')}]])
words = [w for w, c in zip(vocab, message[0]) for _ in range(c)]
print("message words:", words)
p_not, p_spam = model.predict_proba(message)[0]
print(f"P(spam | message) = {p_spam:.3f}, P(not spam | message) = {p_not:.3f}")
print("prediction:", "spam" if model.predict(message)[0] == 1 else "not spam")
`;

export interface GaussianParams {
	train: LabeledPoint[];
	test: LabeledPoint[];
	/** Your bells per class: means and standard deviations of (length, width). */
	yours: { means: number[]; sds: number[] }[];
}

const rows = (pts: LabeledPoint[]) => pts.map((p) => `    [${p.x1}, ${p.x2}]`).join(',\n');
const r1 = (v: number) => Number(v.toFixed(2));

export const pythonGaussian = ({ train, test, yours }: GaussianParams) => `import numpy as np
from scipy.stats import norm
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

# The shells shown above: length and width in mm; 0 = cockle, 1 = mussel
X = np.array([
${rows(train)}
])
y = np.array([${train.map((p) => p.label).join(', ')}])
X_test = np.array([
${rows(test)}
])
y_test = np.array([${test.map((p) => p.label).join(', ')}])

model = GaussianNB().fit(X, y)
for k, name in enumerate(["cockle", "mussel"]):
    mean, sd = model.theta_[k], np.sqrt(model.var_[k])
    print(f"{name}: length {mean[0]:.1f} ± {sd[0]:.1f} mm, width {mean[1]:.1f} ± {sd[1]:.1f} mm")
print(f"training accuracy {model.score(X, y):.0%}, test accuracy {model.score(X_test, y_test):.0%}")

def surprise(means, sds):
    """Average −log density of each shell under the bells of its own kind."""
    return -np.mean([norm.logpdf(X[i], means[y[i]], sds[y[i]]).sum() for i in range(len(y))])

your_means = np.array([${yours.map((b) => `[${b.means.map(r1).join(', ')}]`).join(', ')}])
your_sds = np.array([${yours.map((b) => `[${b.sds.map(r1).join(', ')}]`).join(', ')}])
print(f"surprise: yours {surprise(your_means, your_sds):.2f}, "
      f"fitted {surprise(model.theta_, np.sqrt(model.var_)):.2f}")

# Within each kind, length and width are correlated: naive Bayes ignores that, QDA keeps it
for k, name in enumerate(["cockle", "mussel"]):
    print(f"correlation within {name}s: {np.corrcoef(X[y == k].T)[0, 1]:.2f}")
qda = QuadraticDiscriminantAnalysis().fit(X, y)
print(f"QDA: training accuracy {qda.score(X, y):.0%}, test accuracy {qda.score(X_test, y_test):.0%}")
`;
