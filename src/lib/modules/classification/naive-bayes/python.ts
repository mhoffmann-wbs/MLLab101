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
