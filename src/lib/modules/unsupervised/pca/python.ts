export interface Params {
	/** [height, arm span] in cm, one row per person. */
	people: number[][];
	/** The reader's axis, degrees from the horizontal (height) axis. */
	angle: number;
}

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

export const pythonDigits = ({ k }: DigitsParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

# Note: the page uses a 600-digit subset (60 per digit) of this dataset,
# here we load all 1797 digits, so the numbers differ slightly.
digits = load_digits()
X = digits.data            # 1797 images of 8x8 pixels, flattened to 64 values (0-16)

k = ${k}
pca = PCA().fit(X)
cumulative = np.cumsum(pca.explained_variance_ratio_)
print(f"{k} components keep {cumulative[k - 1]:.1%} of the variance")
print("components for 90 %:", int(np.argmax(cumulative >= 0.9)) + 1)

# Compress to k numbers per image, then rebuild the image from them
small = PCA(n_components=k).fit(X)
X_back = small.inverse_transform(small.transform(X))

# One example of each digit: original on top, reconstruction below
first = [np.where(digits.target == d)[0][0] for d in range(10)]
fig, axes = plt.subplots(2, 10, figsize=(10, 2.4))
for col, i in enumerate(first):
    axes[0, col].imshow(X[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
    axes[1, col].imshow(X_back[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
for ax in axes.ravel():
    ax.axis("off")
plt.show()

# The first components as images ("eigen-digits"): red positive, blue negative
fig, axes = plt.subplots(1, 6, figsize=(8, 1.6))
for i, ax in enumerate(axes):
    ax.imshow(pca.components_[i].reshape(8, 8), cmap="coolwarm")
    ax.set_title(f"PC{i + 1}")
    ax.axis("off")
plt.show()
`;
