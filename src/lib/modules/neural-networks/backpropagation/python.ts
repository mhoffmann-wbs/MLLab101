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
