import { INGREDIENTS } from '#lib/data/deep.ts';
import type { Point2 } from '#lib/ml/embedding.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';
import { LEARNING_RATE, STEPS, algorithmStart, baskets } from './setup.ts';

export interface Params {
	/** Your map: one [x, y] per ingredient, rounded to three decimals. */
	yours: Point2[];
}

const r3 = (v: number) => String(Number(v.toFixed(3)));
const pointsOf = (map: readonly Point2[], f: (v: number) => string) =>
	'[' + map.map(([x, y]) => `[${f(x)}, ${f(y)}]`).join(', ') + ']';

const data = (
	p: Params
) => `# --- The data: 114 dishes, each a list of ingredient numbers (as in the app) ---
INGREDIENTS = ${JSON.stringify(INGREDIENTS).replace(/,/g, ', ')}
DISHES = [
${baskets.map((b) => `    ${JSON.stringify(b).replace(/,/g, ', ')},`).join('\n')}
]
N = len(INGREDIENTS)

# Every ordered pair (a, b) of two ingredients in the same dish is one observation: "b was with a".
PAIRS = [(a, b) for dish in DISHES for a in dish for b in dish if a != b]
COUNTS = np.zeros((N, N))
for a, b in PAIRS:
    COUNTS[a, b] += 1
print(len(DISHES), "dishes,", len(PAIRS), "ordered pairs")

# --- Your map, as it is in the app right now (x, y for each ingredient) ---
YOURS = np.array(${pointsOf(p.yours, r3)})

# --- The random start: the embedding layer's initial weights, normal with sd 0.1 (the app's seed 4) ---
START = np.array(${pointsOf(algorithmStart, (v) => String(v))})`;

const settings = `LEARNING_RATE = ${LEARNING_RATE}
STEPS = ${STEPS}  # full batch: every step uses all pairs`;

const report = (neighbours: string) => `
# --- The three nearest ingredients of every ingredient on the learned map ---
for a in range(N):
    near = ${neighbours}
    print(f"{INGREDIENTS[a]:>10} -> " + ", ".join(INGREDIENTS[j] for j in near))
`;

const plot = `
# --- Both maps on one canvas: the learned map is rotated/mirrored/shifted onto yours (no scaling) ---
from scipy.linalg import orthogonal_procrustes
c_learned, c_yours = learned.mean(axis=0), YOURS.mean(axis=0)
R, _ = orthogonal_procrustes(learned - c_learned, YOURS - c_yours)
aligned = (learned - c_learned) @ R + c_yours
plt.scatter(*YOURS.T, color="tab:green", alpha=0.4, label="your map")
plt.scatter(*aligned.T, color="tab:orange", label="learned map (aligned)")
for i, name in enumerate(INGREDIENTS):
    plt.annotate(name, aligned[i], textcoords="offset points", xytext=(5, 4))
plt.gca().set_aspect("equal")
plt.legend()
plt.show()
`;

function numpy(p: Params): string {
	return `import numpy as np
import matplotlib.pyplot as plt

${data(p)}

${settings}

# --- The model: P(b | a) = exp(-|e_a - e_b|^2) / sum over j != a of exp(-|e_a - e_j|^2) ---
def probabilities(E):
    D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(axis=2)  # squared distances, N x N
    logits = -D
    np.fill_diagonal(logits, -np.inf)  # an ingredient is never its own partner
    logits -= logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    return P / P.sum(axis=1, keepdims=True)

def loss(E):  # mean -log P(b | a) over all observed pairs
    P = probabilities(E)
    return -(COUNTS[COUNTS > 0] * np.log(P[COUNTS > 0])).sum() / len(PAIRS)

def gradient(E):
    P = probabilities(E)
    # d loss / d (squared distance a-j) = (observed count - total * predicted probability) / N_pairs:
    # more often seen than predicted pulls j towards a, less often pushes it away
    G = (COUNTS - COUNTS.sum(axis=1, keepdims=True) * P) / len(PAIRS)
    both = G + G.T  # every pair of ingredients is in the loss from both sides
    return 2 * (both.sum(axis=1, keepdims=True) * E - both @ E)

# --- Learn the map: Adam, as scikit-learn does it ---
E = START.copy()
m, s = np.zeros_like(E), np.zeros_like(E)
history = [loss(E)]
for t in range(1, STEPS + 1):
    g = gradient(E)
    m = 0.9 * m + 0.1 * g
    s = 0.999 * s + 0.001 * g ** 2
    step = LEARNING_RATE * np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
    E = E - step * m / (np.sqrt(s) + 1e-8)
    history.append(loss(E))
learned = E

print("guessing uniformly among the other 11 ingredients:", round(np.log(N - 1), 4))
for t in (0, 10, 50, 100, STEPS):
    print(f"loss after {t:>3} steps: {history[t]:.4f}")
print(f"your map: {loss(YOURS):.4f}")
${report('np.argsort(((learned - learned[a]) ** 2).sum(axis=1))[1:4]')}${plot}`;
}

function pytorch(p: Params): string {
	return `import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)  # the app computes in float64

${data(p)}

${settings}

# The lookup table is an embedding layer: row i is the point of ingredient i.
embedding = nn.Embedding(N, 2)
with torch.no_grad():
    embedding.weight.copy_(torch.tensor(START))

a_idx = torch.tensor([a for a, b in PAIRS])
b_idx = torch.tensor([b for a, b in PAIRS])
eye = torch.eye(N, dtype=torch.bool)

def pair_loss(E):
    # logits[a, j] = -|e_a - e_j|^2, an ingredient is never its own partner;
    # cross_entropy = mean of -log softmax(logits[a])[b] over the pairs
    logits = (-torch.cdist(E, E) ** 2).masked_fill(eye, float("-inf"))
    return F.cross_entropy(logits[a_idx], b_idx)

# Where epsilon goes differs: scikit-learn (and the app) add it to sqrt(v) before the bias correction,
# PyTorch after it. With epsilon = 1e-8 that is a negligible difference, so the numbers should agree
# with the app and NumPy to about four decimals.
optimizer = torch.optim.Adam(embedding.parameters(), lr=LEARNING_RATE, eps=1e-8)
history = []
for t in range(STEPS + 1):
    loss = pair_loss(embedding.weight)
    history.append(loss.item())
    if t < STEPS:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
learned = embedding.weight.detach().numpy()

print("guessing uniformly among the other 11 ingredients:", round(float(np.log(N - 1)), 4))
for t in (0, 10, 50, 100, STEPS):
    print(f"loss after {t:>3} steps: {history[t]:.4f}")
print(f"your map: {pair_loss(torch.tensor(YOURS)).item():.4f}")
${report('np.argsort(((learned - learned[a]) ** 2).sum(axis=1))[1:4]')}${plot}`;
}

function keras(p: Params): string {
	return `import numpy as np
import tensorflow as tf  # the TensorFlow backend, for the gradient tape
import keras
from keras import ops
import matplotlib.pyplot as plt

keras.backend.set_floatx("float64")  # the app computes in float64

${data(p)}

${settings}

# The lookup table is an Embedding layer: row i is the point of ingredient i.
embedding = keras.layers.Embedding(N, 2)
embedding.build((None,))
embedding.set_weights([START])

a_idx = np.array([a for a, b in PAIRS])
b_idx = np.array([b for a, b in PAIRS])
eye = np.eye(N, dtype=bool)

def pair_loss(E):
    # logits[a, j] = -|e_a - e_j|^2, an ingredient is never its own partner;
    # the loss is the mean of -log softmax(logits[a])[b] over the pairs
    sq = ops.sum((E[:, None, :] - E[None, :, :]) ** 2, axis=2)
    logits = ops.where(eye, -np.inf, -sq)
    log_p = ops.log_softmax(ops.take(logits, a_idx, axis=0), axis=1)
    return -ops.mean(ops.take_along_axis(log_p, b_idx[:, None], axis=1))

# Keras' Adam places epsilon like scikit-learn does (next to sqrt(v), before the bias correction),
# so the numbers should agree with the app and NumPy to about four decimals.
optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE, epsilon=1e-8)
history = []
for t in range(STEPS + 1):
    with tf.GradientTape() as tape:
        loss = pair_loss(embedding.weights[0])
    history.append(float(loss))
    if t < STEPS:
        optimizer.apply_gradients([(tape.gradient(loss, embedding.weights[0]), embedding.weights[0])])
learned = embedding.get_weights()[0]

print("guessing uniformly among the other 11 ingredients:", round(float(np.log(N - 1)), 4))
for t in (0, 10, 50, 100, STEPS):
    print(f"loss after {t:>3} steps: {history[t]:.4f}")
print(f"your map: {float(pair_loss(ops.convert_to_tensor(YOURS))):.4f}")
${report('np.argsort(((learned - learned[a]) ** 2).sum(axis=1))[1:4]')}${plot}`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});
