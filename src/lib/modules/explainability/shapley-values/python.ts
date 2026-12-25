import { APPLICATION_FEATURES } from '#lib/data/applications.ts';
import { pythonPreamble } from '../model.ts';

export interface Params {
	/** Row of the test set that is explained. */
	row: number;
	/** The last order you built (feature indices), if any. */
	order: number[] | null;
}

export const python = ({ row, order }: Params) => `${pythonPreamble(['import itertools, math'])}
# The applicant to explain (row ${row} of the test set) and the background: the training rows
x = X_test.iloc[${row}].to_numpy(dtype=float)
background = X_train.to_numpy(dtype=float)
p = len(features)  # ${APPLICATION_FEATURES.length} features

def predict(Z):
    return model.predict_proba(pd.DataFrame(Z, columns=features))[:, 1]

# v(S): the mean prediction over the background rows, with the features in S set to this applicant's values
cache = {}
def v(S):
    S = frozenset(S)
    if S not in cache:
        Z = background.copy()
        for j in S:
            Z[:, j] = x[j]
        cache[S] = predict(Z).mean()
    return cache[S]

base, prediction = v([]), v(range(p))
print(f"base value {base:.3f}, prediction {prediction:.3f}, difference {prediction - base:+.3f}")

# Add the features one at a time in a fixed order and book each change to the feature just added
def order_contributions(order):
    contrib = np.zeros(p)
    for k, j in enumerate(order):
        contrib[j] = v(order[: k + 1]) - v(order[:k])
    return contrib
${
	order
		? `
your_order = [${order.join(', ')}]  # ${order.map((j) => APPLICATION_FEATURES[j]).join(' -> ')}
for j, c in zip(your_order, order_contributions(your_order)[your_order]):
    print(f"  {features[j]:<14} {c:+.3f}")
`
		: ''
}
# Average over all 6! = 720 orders ...
orders = list(itertools.permutations(range(p)))
average = np.mean([order_contributions(list(o)) for o in orders], axis=0)

# ... or the same thing as a weighted sum over the 2^p coalitions:
# phi_j = sum over S not containing j of |S|! (p - |S| - 1)! / p! * (v(S + j) - v(S))
phi = np.zeros(p)
for j in range(p):
    others = [k for k in range(p) if k != j]
    for size in range(p):
        w = math.factorial(size) * math.factorial(p - size - 1) / math.factorial(p)
        for S in itertools.combinations(others, size):
            phi[j] += w * (v(S + (j,)) - v(S))

print("Shapley values:")
for j in np.argsort(-np.abs(phi)):
    print(f"  {features[j]:<14} {phi[j]:+.3f}")
print(f"sum = {phi.sum():+.3f}   prediction - base = {prediction - base:+.3f}")
print("both ways agree:", np.allclose(phi, average))

# With the shap library (pip install shap; not available in the browser) it is one call:
# import shap
# explainer = shap.Explainer(
#     lambda X: model.predict_proba(X)[:, 1],
#     shap.maskers.Independent(X_train, max_samples=240),
#     algorithm="exact",
# )
# print(explainer(X_test.iloc[[${row}]]).values[0])  # the same numbers
`;
