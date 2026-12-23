export interface Params {
	/** 'beak': wing (cm) and beak (mm); 'weight': wing (cm) and body weight (g). */
	example: 'beak' | 'weight';
	/** Weight example only: standardise both features before measuring distances. */
	scaled: boolean;
	/** Training birds: wing length (cm), the second feature, species index. */
	wing: number[];
	second: number[];
	species: number[];
	names: string[];
	k: number;
	/** The query point as currently placed. */
	query: [number, number];
}

export const python = (p: Params) => (p.example === 'weight' ? weightSnippet(p) : beakSnippet(p));

const beakSnippet = ({
	wing,
	second: beak,
	species,
	names,
	k,
	query
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

# The birds shown above: wing length (cm), beak length (mm) and species
wing = [${wing.join(', ')}]
beak = [${beak.join(', ')}]
species = [${species.join(', ')}]
names = [${names.map((n) => `"${n}"`).join(', ')}]
X = np.column_stack([wing, beak])
y = np.array(species)

# The new bird and the k you chose
k = ${k}
query = np.array([[${query[0]}, ${query[1]}]])

model = KNeighborsClassifier(n_neighbors=k).fit(X, y)
dist, idx = model.kneighbors(query)
print(f"{k} nearest neighbours of {query[0]}:")
for d, i in zip(dist[0], idx[0]):
    print(f"  {names[y[i]]:9s} at ({X[i, 0]:.2f}, {X[i, 1]:.2f}), distance {d:.2f}")
votes = np.bincount(y[idx[0]], minlength=len(names))
print("votes:", dict(zip(names, votes.tolist())))
print("prediction:", names[model.predict(query)[0]])

# Accuracy for every k: each bird is classified from all the others (leave-one-out)
ks = range(1, 26)
acc = [
    cross_val_score(KNeighborsClassifier(n_neighbors=j), X, y, cv=LeaveOneOut()).mean()
    for j in ks
]
print(f"leave-one-out accuracy at k = {k}: {acc[k - 1]:.3f}")

plt.plot(list(ks), acc, marker="o")
plt.axvline(k, linestyle="--", color="gray")
plt.xlabel("k (number of neighbours)")
plt.ylabel("leave-one-out accuracy")
plt.show()
`;

const weightSnippet = ({
	wing,
	second: weight,
	species,
	names,
	k,
	query,
	scaled
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# The birds shown above: wing length (cm), body weight (g) and species
wing = [${wing.join(', ')}]
weight = [${weight.join(', ')}]
species = [${species.join(', ')}]
names = [${names.map((n) => `"${n}"`).join(', ')}]
X = np.column_stack([wing, weight])
y = np.array(species)
print("standard deviation: wing", X[:, 0].std().round(2), "cm, weight", X[:, 1].std().round(1), "g")


def knn(n, scaled):
    """k-NN on raw units, or after a StandardScaler (fitted on the training rows only)."""
    model = KNeighborsClassifier(n_neighbors=n)
    return make_pipeline(StandardScaler(), model) if scaled else model


# The new bird, the k you chose and whether the features are standardised
k = ${k}
scaled = ${scaled ? 'True' : 'False'}
query = np.array([[${query[0]}, ${query[1]}]])

model = knn(k, scaled).fit(X, y)
if scaled:
    dist, idx = model[-1].kneighbors(model[0].transform(query))
else:
    dist, idx = model.kneighbors(query)
print(f"{k} nearest neighbours of {query[0]}:")
for d, i in zip(dist[0], idx[0]):
    print(f"  {names[y[i]]:9s} at ({X[i, 0]:.1f} cm, {X[i, 1]:.0f} g), distance {d:.2f}")
print("prediction:", names[model.predict(query)[0]])

# Leave-one-out accuracy for every k, raw and standardised
ks = range(1, 26)
loo = LeaveOneOut()
acc_raw = [cross_val_score(knn(j, False), X, y, cv=loo).mean() for j in ks]
acc_scaled = [cross_val_score(knn(j, True), X, y, cv=loo).mean() for j in ks]
print(f"k = {k}: raw {acc_raw[k - 1]:.3f}, standardised {acc_scaled[k - 1]:.3f}")

plt.plot(list(ks), acc_raw, marker="o", label="raw (cm, g)")
plt.plot(list(ks), acc_scaled, marker="o", label="standardised")
plt.axvline(k, linestyle="--", color="gray")
plt.xlabel("k (number of neighbours)")
plt.ylabel("leave-one-out accuracy")
plt.legend()
plt.show()
`;
