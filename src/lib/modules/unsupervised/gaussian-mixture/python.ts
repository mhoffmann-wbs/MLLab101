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
