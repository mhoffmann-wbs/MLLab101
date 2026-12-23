export interface Params {
	/** Training birds: wing length (cm), beak length (mm), species index. */
	wing: number[];
	beak: number[];
	species: number[];
	names: string[];
	k: number;
	/** The query point as currently placed. */
	query: [number, number];
}

export const python = ({ wing, beak, species, names, k, query }: Params) => `import numpy as np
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
