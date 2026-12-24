export interface Component {
	mx: number;
	my: number;
	rx: number;
	ry: number;
	/** Angle of the long axis in radians, counter-clockwise from the x axis. */
	angle: number;
}

export interface Params {
	x: number[];
	y: number[];
	/** Your three ellipses. */
	components: Component[];
}

const num = (v: number, d = 3) => Number(v.toFixed(d));

export const python = ({ x, y, components }: Params) => {
	const k = components.length;
	const rows = (f: (c: Component) => string) => components.map((c) => `    ${f(c)},`).join('\n');
	return `import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture

# The fish shown above: length (cm) and weight (dag)
length = np.array([${x.join(', ')}])
weight = np.array([${y.join(', ')}])
X = np.column_stack([length, weight])

# Your ellipses: centre, 1-sigma half axes and the angle of the long axis
centres = np.array([
${rows((c) => `[${num(c.mx)}, ${num(c.my)}]`)}
])
half_axes = np.array([
${rows((c) => `[${num(c.rx)}, ${num(c.ry)}]`)}
])
angles = np.array([${components.map((c) => num(c.angle)).join(', ')}])

def covariance(rx, ry, angle):
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return R @ np.diag([rx**2, ry**2]) @ R.T

your_cov = np.array([covariance(*a, t) for a, t in zip(half_axes, angles)])
your_weights = np.full(${k}, 1 / ${k})

# Score of your ellipses: mean log-likelihood per fish
density = sum(w * multivariate_normal(m, c).pdf(X)
              for w, m, c in zip(your_weights, centres, your_cov))
print("your ellipses, mean log-likelihood:", round(np.log(density).mean(), 3))

# The algorithm: EM, started from your ellipses
gm = GaussianMixture(${k}, covariance_type="full", weights_init=your_weights,
                     means_init=centres, precisions_init=np.linalg.inv(your_cov),
                     max_iter=100, random_state=0).fit(X)
print("iterations:", gm.n_iter_)
print("weights:", gm.weights_.round(3))
print("means:\\n", gm.means_.round(2))
print("covariances:\\n", gm.covariances_.round(2))
print("mean log-likelihood per fish:", round(gm.score(X), 3))

# Soft assignment: one probability per species
print("probabilities of the first three fish:\\n", gm.predict_proba(X[:3]).round(3))

def outline(mean, cov, sigma=1.0):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 100)
    circle = np.stack([np.cos(t), np.sin(t)])
    return mean[:, None] + vecs @ (sigma * np.sqrt(vals)[:, None] * circle)

labels = gm.predict(X)
plt.scatter(length, weight, c=labels, cmap="viridis", s=18)
for mean, cov in zip(gm.means_, gm.covariances_):
    for s in (1, 2):
        xy = outline(mean, cov, s)
        plt.plot(xy[0], xy[1], color="black", linewidth=1)
plt.xlabel("length (cm)")
plt.ylabel("weight (dag)")
plt.show()
`;
};

export interface SurveyParams {
	x: number[];
	y: number[];
	/** Your choice: number of clouds and covariance type. */
	k: number;
	covType: 'spherical' | 'diag' | 'tied' | 'full';
}

/** Second example: BIC over k = 1…6 and the four covariance types on the river survey. */
export const pythonSurvey = ({ x, y, k, covType }: SurveyParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# The river survey shown above: length (cm) and weight (dag) of 125 fish
length = np.array([${x.join(', ')}])
weight = np.array([${y.join(', ')}])
X = np.column_stack([length, weight])

def fit(k, cov_type):
    # Best of 10 k-means starts; a tight tolerance so EM really converges
    return GaussianMixture(k, covariance_type=cov_type, n_init=10, tol=1e-6,
                           max_iter=500, random_state=0).fit(X)

# Your choice
mine = fit(${k}, "${covType}")
print("your choice: k = ${k}, ${covType}")
print("  -2 x log-likelihood:", round(-2 * len(X) * mine.score(X), 1))
print("  parameters:", mine._n_parameters(), "x ln", len(X), "=",
      round(mine._n_parameters() * np.log(len(X)), 1))
print("  BIC:", round(mine.bic(X), 1))

# The algorithm: every shape with k = 1 to 6, lowest BIC wins
types = ["spherical", "diag", "tied", "full"]
ks = range(1, 7)
bic = {t: [fit(k, t).bic(X) for k in ks] for t in types}
for t in types:
    print(f"{t:9s}", " ".join(f"{b:7.1f}" for b in bic[t]))
best_t, best_k = min(((t, k) for t in types for k in ks), key=lambda c: bic[c[0]][c[1] - 1])
print("lowest BIC:", best_t, "k =", best_k)

def full_covariances(gm):
    """Covariances as 2x2 matrices, whatever the covariance type."""
    c = gm.covariances_
    if gm.covariance_type == "tied":
        return np.repeat(c[None], gm.n_components, axis=0)
    if gm.covariance_type == "diag":
        return np.array([np.diag(v) for v in c])
    if gm.covariance_type == "spherical":
        return np.array([np.eye(2) * v for v in c])
    return c

def outline(mean, cov, sigma=1.0):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 100)
    circle = np.stack([np.cos(t), np.sin(t)])
    return mean[:, None] + vecs @ (sigma * np.sqrt(vals)[:, None] * circle)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
for t in types:
    ax1.plot(list(ks), bic[t], marker="o", label=t)
ax1.set_xlabel("number of clouds k")
ax1.set_ylabel("BIC (lower is better)")
ax1.legend()

best = fit(best_k, best_t)
ax2.scatter(length, weight, c=best.predict(X), cmap="viridis", s=14)
for mean, cov in zip(best.means_, full_covariances(best)):
    for s in (1, 2):
        xy = outline(mean, cov, s)
        ax2.plot(xy[0], xy[1], color="black", linewidth=1)
ax2.set_xlabel("length (cm)")
ax2.set_ylabel("weight (dag)")
ax2.set_title(f"{best_t}, k = {best_k}")
plt.show()
`;
