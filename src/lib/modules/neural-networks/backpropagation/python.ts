export interface Params {
	/** The input and its target. */
	x: number[];
	t: number;
	/** Flat parameter vector: w11, w12, w21, w22, b1, b2, v1, v2, c. */
	v: number[];
	learningRate: number;
}

const num = (v: number) => String(Number(v.toFixed(6)));
const row = (r: number[]) => `[${r.map(num).join(', ')}]`;

export const python = ({ x, t, v, learningRate }: Params) => `import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# One training example and a 2-2-1 network with sigmoid hidden units and a sigmoid output
x = np.array(${row(x)})
t = ${num(t)}

# W1[i, j] is the weight from input i to hidden unit j: [[w11, w12], [w21, w22]]
W1 = np.array([${row(v.slice(0, 2))}, ${row(v.slice(2, 4))}])
b1 = np.array(${row(v.slice(4, 6))})
v2 = np.array(${row(v.slice(6, 8))})  # hidden unit j -> output
c = ${num(v[8])}
eta = ${num(learningRate)}

def forward(W1, b1, v2, c):
    z = x @ W1 + b1              # hidden pre-activations
    h = sigmoid(z)               # hidden activations
    zo = h @ v2 + c              # output pre-activation
    y = sigmoid(zo)              # prediction
    loss = -(t * np.log(y) + (1 - t) * np.log(1 - y))
    return z, h, zo, y, loss

# 1. Forward pass
z, h, zo, y, loss = forward(W1, b1, v2, c)
print("z1, z2      =", z.round(4))
print("h1, h2      =", h.round(4))
print("zo, y_hat   =", round(zo, 4), round(y, 4))
print("loss        =", round(loss, 4))

# 2. Output delta: with a sigmoid output and log loss, dL/dzo = y_hat - t
delta_o = y - t
print("delta_o     =", round(delta_o, 4))

# 3. Gradients of the output weights and bias
g_v2 = h * delta_o
g_c = delta_o
print("dL/dv1, dL/dv2, dL/dc =", g_v2.round(4), round(g_c, 4))

# 4. Hidden deltas: send delta_o back through v2, times the slope sigma'(z) = h (1 - h)
delta_h = v2 * delta_o * h * (1 - h)
print("delta_1, delta_2 =", delta_h.round(4))

# 5. Gradients of the first layer: input times delta
g_W1 = np.outer(x, delta_h)
g_b1 = delta_h
print("dL/dW1 =", g_W1.round(4).tolist())
print("dL/db1 =", g_b1.round(4))

# 6. One gradient-descent step
W1n, b1n, v2n, cn = W1 - eta * g_W1, b1 - eta * g_b1, v2 - eta * g_v2, c - eta * g_c
print("new weights:", W1n.round(4).tolist(), b1n.round(4), v2n.round(4), round(cn, 4))
print("loss after the update =", round(forward(W1n, b1n, v2n, cn)[4], 4))

# Check: nudge every weight by a tiny amount (one extra forward pass per weight)
params = np.concatenate([W1.ravel(), b1, v2, [c]])
grads = np.concatenate([g_W1.ravel(), g_b1, g_v2, [g_c]])

def loss_of(p):
    return forward(p[:4].reshape(2, 2), p[4:6], p[6:8], p[8])[4]

eps = 1e-6
numeric = np.array([
    (loss_of(params + eps * np.eye(9)[k]) - loss_of(params - eps * np.eye(9)[k])) / (2 * eps)
    for k in range(9)
])
print("finite differences:", numeric.round(4))
print("largest difference to backprop:", np.abs(numeric - grads).max())
`;

export interface ChainParams {
	x: number[];
	t: number;
	/** Flat parameter vector of the 2-2-2-1 net: W1 (row by row), b1, W2, b2, W3, b3. */
	v: number[];
	activation: 'logistic' | 'relu';
	learningRate: number;
}

const mat = (v: number[]) => `[${row(v.slice(0, 2))}, ${row(v.slice(2, 4))}]`;

export const pythonChain = ({ x, t, v, activation, learningRate }: ChainParams) => {
	const relu = activation === 'relu';
	return `import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Hidden activation and its slope, written with the unit's output a = f(z)
${
	relu
		? `def f(z):
    return np.maximum(0, z)

def f_slope(a):
    return (a > 0).astype(float)   # ReLU' = 1 where z > 0, else 0`
		: `def f(z):
    return sigmoid(z)

def f_slope(a):
    return a * (1 - a)             # sigma' = h (1 - h), at most 0.25`
}

# One training example and a 2-2-2-1 network: two hidden layers (${relu ? 'ReLU' : 'sigmoid'}), sigmoid output, log loss
x = np.array(${row(x)})
t = ${num(t)}

# W[l][i, j] is the weight from unit i of one layer to unit j of the next
W = [np.array(${mat(v.slice(0, 4))}),        # x -> h  (w)
     np.array(${mat(v.slice(6, 10))}),       # h -> g  (u)
     np.array([[${num(v[12])}], [${num(v[13])}]])]  # g -> y  (v)
b = [np.array(${row(v.slice(4, 6))}), np.array(${row(v.slice(10, 12))}), np.array([${num(v[14])}])]
eta = ${num(learningRate)}

def forward(W, b):
    a = [x]
    for l in range(3):
        z = a[-1] @ W[l] + b[l]
        a.append(sigmoid(z) if l == 2 else f(z))
    y = a[-1][0]
    loss = -(t * np.log(y) + (1 - t) * np.log(1 - y))
    return a, loss

# Forward pass, keeping every activation
a, loss = forward(W, b)
for l, name in enumerate(["h", "g", "y_hat"], start=1):
    print(f"{name:6s}=", a[l].round(4))
print("loss  =", round(loss, 4))

# Backward pass: delta at the output, then one layer down at a time
delta = [None, None, a[3] - t]               # sigmoid output + log loss: y_hat - t
for l in (1, 0):
    delta[l] = (W[l + 1] @ delta[l + 1]) * f_slope(a[l + 1])
g_W = [np.outer(a[l], delta[l]) for l in range(3)]
g_b = [delta[l] for l in range(3)]
for l, name in zip((2, 1, 0), ("v (g -> y)", "u (h -> g)", "w (x -> h)")):
    print(f"delta for {name}:", delta[l].round(4), " dL/dW:", g_W[l].round(4).ravel())

# How big are the gradients per layer? Sigmoids shrink them on the way back.
size = [np.abs(g).mean() for g in g_W]
for l, name in zip((2, 1, 0), ("output layer", "middle layer", "first layer")):
    print(f"mean |dL/dw| {name:13s}: {size[l]:.4f}  ({size[l] / size[2]:.1%} of the output layer's)")

# One gradient-descent step
W_new = [W[l] - eta * g_W[l] for l in range(3)]
b_new = [b[l] - eta * g_b[l] for l in range(3)]
print("loss after the update =", round(forward(W_new, b_new)[1], 4))

# Check against scikit-learn's own backpropagation (a private method, so this may change between versions)
from sklearn.neural_network import MLPClassifier
m = MLPClassifier(hidden_layer_sizes=(2, 2), activation="${activation}", alpha=0.0)
m.coefs_, m.intercepts_ = [w.copy() for w in W], [c.copy() for c in b]
m.n_layers_, m.n_outputs_, m.out_activation_ = 4, 1, "logistic"
cg = [np.empty_like(w) for w in W]
ig = [np.empty_like(c) for c in b]
_, cg, ig = m._backprop(x[None, :], np.array([[t]]), None, [x[None, :], None, None, None], [None] * 3, cg, ig)
print("largest difference to sklearn:", max(np.abs(cg[l] - g_W[l]).max() for l in range(3)))
`;
};
