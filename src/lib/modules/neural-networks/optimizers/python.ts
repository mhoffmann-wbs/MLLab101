export interface Params {
	surface: 'ravine' | 'banana' | 'valleys';
	kind: 'sgd' | 'momentum' | 'nesterov' | 'adam';
	learningRate: number;
	momentum: number;
	steps: number;
	start: [number, number];
}

const num = (v: number) => Number(v.toPrecision(6));

const SURFACES = {
	ravine: `# A narrow valley, tilted by 30 degrees: f = 0.5 * (u^2 + 25 v^2)
cos30, sin30 = np.cos(np.pi / 6), np.sin(np.pi / 6)

def f(p):
    u, v = cos30 * p[0] + sin30 * p[1], -sin30 * p[0] + cos30 * p[1]
    return 0.5 * (u**2 + 25 * v**2)

def grad(p):
    u, v = cos30 * p[0] + sin30 * p[1], -sin30 * p[0] + cos30 * p[1]
    return np.array([u * cos30 - 25 * v * sin30, u * sin30 + 25 * v * cos30])

minimum = np.array([0.0, 0.0])`,
	banana: `# Rosenbrock's banana: f = (1 - x)^2 + 5 (y - x^2)^2
def f(p):
    x, y = p
    return (1 - x) ** 2 + 5 * (y - x**2) ** 2

def grad(p):
    x, y = p
    return np.array([-2 * (1 - x) - 20 * x * (y - x**2), 10 * (y - x**2)])

minimum = np.array([1.0, 1.0])`,
	valleys: `# Two valleys and a ridge: f = (x^2 - 1)^2 + 0.3 x + y^2, shifted so the deeper minimum has loss 0
def along_x(x):
    return (x**2 - 1) ** 2 + 0.3 * x

deep = np.roots([4, 0, -4, 0.3]).real.min()   # where g'(x) = 4x^3 - 4x + 0.3 = 0
shallow = np.roots([4, 0, -4, 0.3]).real.max()
c = -along_x(deep)

def f(p):
    x, y = p
    return along_x(x) + y**2 + c

def grad(p):
    x, y = p
    return np.array([4 * x**3 - 4 * x + 0.3, 2 * y])

minimum = np.array([deep, 0.0])`
};

const BOUNDS = {
	ravine: ['-4, 4', '-3, 3'],
	banana: ['-2, 2', '-1, 3'],
	valleys: ['-2, 2', '-1.5, 1.5']
};

const UPDATES = {
	sgd: `    p = p - lr * g`,
	momentum: `    v = mu * v - lr * g
    p = p + v`,
	nesterov: `    v = mu * v - lr * g
    p = p + mu * v - lr * g`,
	adam: `    m = b1 * m + (1 - b1) * g
    s = b2 * s + (1 - b2) * g**2
    lr_t = lr * np.sqrt(1 - b2**t) / (1 - b1**t)   # bias correction folded into the step
    p = p - lr_t * m / (np.sqrt(s) + eps)`
};

export const python = ({
	surface,
	kind,
	learningRate,
	momentum,
	steps,
	start
}: Params) => `import numpy as np
import matplotlib.pyplot as plt

${SURFACES[surface]}

# The optimiser: ${kind}, the same update rule as scikit-learn's MLPClassifier uses
lr = ${num(learningRate)}
${kind === 'momentum' || kind === 'nesterov' ? `mu = ${num(momentum)}\n` : ''}${kind === 'adam' ? 'b1, b2, eps = 0.9, 0.999, 1e-8\n' : ''}steps = ${steps}

p = np.array([${num(start[0])}, ${num(start[1])}])
path = [p]
v = np.zeros(2)          # velocity (momentum, Nesterov)
m = np.zeros(2)          # running mean of the gradient (Adam)
s = np.zeros(2)          # running mean of the squared gradient (Adam)
for t in range(1, steps + 1):
    g = grad(p)
${UPDATES[kind]}
    path.append(p)
path = np.array(path)

losses = np.array([f(q) for q in path])
print(f"start:       loss = {losses[0]:.4g}")
print(f"after ${steps} steps: loss = {losses[-1]:.4g} at ({path[-1][0]:.3f}, {path[-1][1]:.3f})")
print(f"best of the first 15 steps: loss = {losses[:16].min():.4g}")

# Contours of the surface with the path on top
gx = np.linspace(${BOUNDS[surface][0]}, 200)
gy = np.linspace(${BOUNDS[surface][1]}, 200)
X, Y = np.meshgrid(gx, gy)
Z = np.array([[f((a, b)) for a in gx] for b in gy])
plt.contour(X, Y, Z, levels=np.geomspace(Z.min() + 1e-3, Z.max(), 14), cmap="Blues_r")
plt.plot(path[:, 0], path[:, 1], "o-", color="tab:orange", markersize=3, label="${kind}")
plt.plot(*minimum, "*", color="black", markersize=12, label="minimum")${
	surface === 'valleys'
		? `
plt.plot(shallow, 0, "o", mfc="none", color="black", markersize=10, label="shallow valley")
print("ended in the", "deep" if path[-1][0] < 0 else "shallow", "valley")`
		: ''
}
plt.xlim(gx[0], gx[-1])
plt.ylim(gy[0], gy[-1])
plt.legend()
plt.show()
`;
