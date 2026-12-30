import { loadDigitsPython } from '#lib/python/digits.ts';
export interface Params {
	/** [height, arm span] in cm, one row per person. */
	people: number[][];
	/** The reader's axis, degrees from the horizontal (height) axis. */
	angle: number;
}

export type Units = 'm' | 'cm' | 'mm' | 'z';

export interface UnitsParams {
	/** [height in cm, weight in kg], one row per person. */
	people: number[][];
	units: Units;
	/** The reader's axis, degrees from the horizontal (height) axis. */
	angle: number;
}

const UNIT_EXPR: Record<Units, [string, string]> = {
	m: ['X_cm * [0.01, 1]', 'height in m, weight in kg'],
	cm: ['X_cm', 'height in cm, weight in kg'],
	mm: ['X_cm * [10, 1]', 'height in mm, weight in kg'],
	z: ['StandardScaler().fit_transform(X_cm)', 'both standardised']
};

export const pythonUnits = ({ people, units, angle }: UnitsParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# The people shown above: height in cm and weight in kg
X_cm = np.array([
${people.map((p) => `    [${p[0]}, ${p[1]}],`).join('\n')}
])

def pc1_report(X, name):
    pca = PCA().fit(X)
    w = pca.components_[0]
    angle = np.degrees(np.arctan2(w[1], w[0])) % 180
    # Share of each feature's own variance that PC1 keeps
    kept = w**2 * pca.explained_variance_[0] / X.var(axis=0, ddof=1)
    print(f"{name:13} PC1 at {angle:5.1f} degrees, keeps {pca.explained_variance_ratio_[0]:.1%}"
          f" (height {kept[0]:.0%}, weight {kept[1]:.0%})")

# Same people, four choices of units
pc1_report(X_cm * [0.01, 1], "m, kg")
pc1_report(X_cm, "cm, kg")
pc1_report(X_cm * [10, 1], "mm, kg")
pc1_report(StandardScaler().fit_transform(X_cm), "standardised")

# Your axis in the units you chose: ${UNIT_EXPR[units][1]}
X = ${UNIT_EXPR[units][0]}
angle = np.radians(${Number(angle.toFixed(1))})
w = np.array([np.cos(angle), np.sin(angle)])
your_var = np.var(X @ w, ddof=1)
total_var = X.var(axis=0, ddof=1).sum()
print(f"your axis:  share {your_var / total_var:.1%}")

# Equal scaling on both axes: the picture PCA works with
pca = PCA().fit(X)
mean = pca.mean_
plt.scatter(X[:, 0], X[:, 1], s=15)
for comp, var, name in zip(pca.components_, pca.explained_variance_, ["PC1", "PC2"]):
    plt.annotate("", mean + 2 * np.sqrt(var) * comp, mean,
                 arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2))
plt.axline(mean, mean + w, linestyle="--", color="tab:green", label="your axis")
plt.gca().set_aspect("equal", adjustable="datalim")
plt.xlabel("height")
plt.ylabel("weight")
plt.legend()
plt.show()
`;

export interface DigitsParams {
	k: number;
}

export const python = ({ people, angle }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# The people shown above: height and arm span in cm (both in cm, so no scaling is needed)
X = np.array([
${people.map((p) => `    [${p[0]}, ${p[1]}],`).join('\n')}
])

# Your axis: a unit vector at this angle from the height axis
angle = np.radians(${Number(angle.toFixed(1))})
w = np.array([np.cos(angle), np.sin(angle)])
your_var = np.var(X @ w, ddof=1)    # variance of the projections
total_var = X.var(axis=0, ddof=1).sum()
print(f"your axis:  variance {your_var:.1f}, share {your_var / total_var:.1%}")

# The algorithm: PCA centres the data and finds the best directions
pca = PCA().fit(X)
print("PC1:", pca.components_[0].round(3), f"share {pca.explained_variance_ratio_[0]:.1%}")
print("PC2:", pca.components_[1].round(3), f"share {pca.explained_variance_ratio_[1]:.1%}")
pc1_angle = np.degrees(np.arctan2(pca.components_[0][1], pca.components_[0][0])) % 180
print(f"PC1 points at {pc1_angle:.1f} degrees")

mean = pca.mean_
plt.scatter(X[:, 0], X[:, 1], s=15)
for comp, var, name in zip(pca.components_, pca.explained_variance_, ["PC1", "PC2"]):
    plt.arrow(*mean, *(2 * np.sqrt(var) * comp), width=0.2, color="tab:orange")
    plt.text(*(mean + 2.3 * np.sqrt(var) * comp), name)
plt.axline(mean, slope=np.tan(angle), linestyle="--", color="tab:green", label="your axis")
plt.gca().set_aspect("equal")
plt.xlabel("height (cm)")
plt.ylabel("arm span (cm)")
plt.legend()
plt.show()
`;

export interface CloudParams {
	/** [x1, x2], one row per point. */
	points: number[][];
	rho: number;
	/** The reader's axis, degrees from the x1 axis. */
	angle: number;
}

export const pythonCloud = ({ points, rho, angle }: CloudParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# The cloud shown above: x1 and x2 with standard deviation 1, correlation ${rho}
X = np.array([
${points.map((p) => `    [${p[0]}, ${p[1]}],`).join('\n')}
])
print("standard deviations:", X.std(axis=0, ddof=1).round(2))
print("correlation:", np.corrcoef(X.T)[0, 1].round(2))

# Your axis and the one at right angles: their variances always add up to the total
angle = np.radians(${Number(angle.toFixed(1))})
w = np.array([np.cos(angle), np.sin(angle)])
v = np.array([-np.sin(angle), np.cos(angle)])
total_var = X.var(axis=0, ddof=1).sum()
for name, axis in [("your axis", w), ("at right angles", v)]:
    var = np.var(X @ axis, ddof=1)
    print(f"{name:16} variance {var:.2f}, share {var / total_var:.1%}")

pca = PCA().fit(X)
pc1_angle = np.degrees(np.arctan2(pca.components_[0][1], pca.components_[0][0])) % 180
print(f"PC1 points at {pc1_angle:.1f} degrees and keeps {pca.explained_variance_ratio_[0]:.1%}")

mean = pca.mean_
plt.scatter(X[:, 0], X[:, 1], s=15)
for comp, var, name in zip(pca.components_, pca.explained_variance_, ["PC1", "PC2"]):
    plt.annotate("", mean + 2 * np.sqrt(var) * comp, mean,
                 arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2))
    plt.text(*(mean + 2.2 * np.sqrt(var) * comp), name)
plt.axline(mean, mean + w, linestyle="--", color="tab:green", label="your axis")
plt.gca().set_aspect("equal", adjustable="datalim")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
`;

export const pythonDigits = ({ k }: DigitsParams) => `import io
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

${loadDigitsPython}

X, target = load_digits14()  # 600 images of 14x14 pixels, flattened to 196 values (0-16)

k = ${k}
pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
print(f"{k} components keep {cumulative[k - 1]:.1%} of the variance")
print("components for 90 %:", int(np.argmax(cumulative >= 0.9)) + 1)

# Compress to k numbers per image, then rebuild the image from them
small = PCA(n_components=k).fit(X)
X_back = small.inverse_transform(small.transform(X))

# One example of each digit: original on top, reconstruction below
first = [np.where(target == d)[0][0] for d in range(10)]
fig, axes = plt.subplots(2, 10, figsize=(10, 2.4))
for col, i in enumerate(first):
    axes[0, col].imshow(X[i].reshape(14, 14), cmap="gray_r", vmin=0, vmax=16)
    axes[1, col].imshow(X_back[i].reshape(14, 14), cmap="gray_r", vmin=0, vmax=16)
for ax in axes.ravel():
    ax.axis("off")
plt.show()

# The first components as images ("eigen-digits"): red positive, blue negative
fig, axes = plt.subplots(1, 6, figsize=(8, 1.6))
for i, ax in enumerate(axes):
    ax.imshow(pca.components_[i].reshape(14, 14), cmap="coolwarm")
    ax.set_title(f"PC{i + 1}")
    ax.axis("off")
plt.show()
`;

export interface Cloud3dParams {
	/** [x1, x2, x3], one row per point. */
	points: number[][];
	/** Standard deviations along the ellipsoid's axes, as generated. */
	sds: [number, number, number];
	/** Your first axis: turn (azimuth) and tilt (elevation), degrees. */
	turn: number;
	tilt: number;
	/** Your second axis: angle within the plane at right angles to the first, degrees (0 = level). */
	angle: number;
}

export const python3d = ({ points, sds, turn, tilt, angle }: Cloud3dParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# The cloud shown above: 60 points in an ellipsoid with standard deviations ${sds.join(', ')}, turned in space
X = np.array([
${points.map((p) => `    [${p[0]}, ${p[1]}, ${p[2]}],`).join('\n')}
])

# Your first axis from turn and tilt, your second at right angles to it
turn, tilt, angle = np.radians([${turn}, ${tilt}, ${angle}])
w1 = np.array([np.cos(tilt) * np.cos(turn), np.cos(tilt) * np.sin(turn), np.sin(tilt)])
level = np.array([-np.sin(turn), np.cos(turn), 0])
uphill = np.array([-np.sin(tilt) * np.cos(turn), -np.sin(tilt) * np.sin(turn), np.cos(tilt)])
w2 = np.cos(angle) * level + np.sin(angle) * uphill

total_var = X.var(axis=0, ddof=1).sum()
for name, w in [("your axis 1", w1), ("your axis 2", w2), ("lost (normal)", np.cross(w1, w2))]:
    var = np.var(X @ w, ddof=1)
    print(f"{name:14} variance {var:.2f}, share {var / total_var:.1%}")

# The algorithm: eigenvectors of the 3 x 3 covariance matrix, longest axis first
pca = PCA(n_components=3).fit(X)
print("components:\\n", pca.components_.round(3))
print("explained variance ratio:", pca.explained_variance_ratio_.round(4))
print(f"PCA's plane keeps {pca.explained_variance_ratio_[:2].sum():.1%}")

mean = pca.mean_
fig = plt.figure(figsize=(12, 4))
ax = fig.add_subplot(1, 3, 1, projection="3d")
ax.scatter(*X.T, s=12)
for comp, var, name in zip(pca.components_, pca.explained_variance_, ["PC1", "PC2", "PC3"]):
    tip = mean + 2 * np.sqrt(var) * comp
    ax.plot(*np.array([mean, tip]).T, color="tab:orange", lw=2)
    ax.text(*tip, name)
for w, name in [(w1, "1"), (w2, "2")]:
    tip = mean + 2 * np.sqrt(np.var(X @ w, ddof=1)) * w
    ax.plot(*np.array([mean, tip]).T, color="tab:green", lw=2, ls="--")
    ax.text(*tip, name)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_zlabel("x3")
ax.set_box_aspect((1, 1, 1))

# Flattened: your plane next to PCA's plane, on the same scale
Z_yours = (X - mean) @ np.column_stack([w1, w2])
Z_pca = pca.transform(X)[:, :2]
lim = 1.1 * np.linalg.norm(X - mean, axis=1).max()
for k, (Z, title) in enumerate([(Z_yours, "your plane"), (Z_pca, "PCA's plane")]):
    a = fig.add_subplot(1, 3, 2 + k)
    a.scatter(Z[:, 0], Z[:, 1], s=12)
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_title(title)
plt.show()
`;
