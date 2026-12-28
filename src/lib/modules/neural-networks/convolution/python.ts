import type { Grid } from '#lib/ml/conv.ts';
import { loadDigitsPython } from '#lib/python/digits.ts';
import { DIGIT_LABELS } from './helpers.ts';

export interface Params {
	which: number;
	shift: number;
	padding: 'valid' | 'same';
	kernel: Grid;
	/** The hidden kernel that made the target maps. */
	mystery: Grid;
	learningRate: number;
	steps: number;
}

const num = (v: number) => String(Number(v.toFixed(4)));
const rows = (g: Grid) => `[${g.map((r) => `[${r.map(num).join(', ')}]`).join(', ')}]`;

export const python = ({
	which,
	shift,
	padding,
	kernel,
	mystery,
	learningRate,
	steps
}: Params) => `import io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

${loadDigitsPython}

# Six handwritten digits as 14x14 grey values (0-16), scaled to 0-1:
# the first image of each of these labels in the 600 digits
X, y = load_digits14()
labels = ${JSON.stringify(DIGIT_LABELS)}
digits = np.array([X[np.argmax(y == label)] for label in labels]).reshape(6, 14, 14) / 16

which, shift, padding = ${which}, ${shift}, "${padding}"
img = digits[which]
if shift:  # move the digit to the right; the left fills with zeros
    img = np.pad(img, ((0, 0), (shift, 0)))[:, :14]

# Your kernel
kernel = np.array(${rows(kernel)}, dtype=float)

# Slide it over the image: at each position 9 products, added up
# (correlate2d does not flip the kernel, exactly like a CNN layer)
feature = correlate2d(img, kernel, mode=padding)
relu = np.maximum(feature, 0)
h, w = relu.shape
pooled = relu[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))
print("feature map:\\n", feature.round(2))
print("after ReLU:\\n", relu.round(2))
print("after 2x2 max pooling:\\n", pooled.round(2))

fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
for ax, (name, m, cmap) in zip(axes, [
    ("image", img, "gray_r"), ("feature map", feature, "RdBu_r"),
    ("ReLU", relu, "RdBu_r"), ("max pooling", pooled, "RdBu_r"),
]):
    lim = None if cmap == "gray_r" else max(abs(feature).max(), 1e-9)
    ax.imshow(m, cmap=cmap, vmin=None if lim is None else -lim, vmax=lim)
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.show()

# The task: a hidden kernel made the target maps (valid padding) from all six digits
mystery = np.array(${rows(mystery)}, dtype=float)
targets = np.array([correlate2d(d, mystery, mode="valid") for d in digits])

def mse(k):
    return np.mean([(correlate2d(d, k, mode="valid") - t) ** 2 for d, t in zip(digits, targets)])

print("your kernel: MSE =", round(mse(kernel), 4))

# The exact answer: least squares on all 3x3 windows (linear regression with 9 inputs)
A = np.vstack([
    np.array([d[r:r + 3, c:c + 3].ravel() for r in range(12) for c in range(12)]) for d in digits
])
best, *_ = np.linalg.lstsq(A, targets.ravel(), rcond=None)
print("least-squares kernel:\\n", best.reshape(3, 3).round(3))
print("its MSE =", mse(best.reshape(3, 3)))

# The algorithm: Adam from your kernel (scikit-learn's form, bias correction folded into the step size)
lr, b1, b2, eps = ${num(learningRate)}, 0.9, 0.999, 1e-8
w, m, s = kernel.ravel().copy(), np.zeros(9), np.zeros(9)
for t in range(1, ${steps} + 1):
    grad = 2 / len(A) * A.T @ (A @ w - targets.ravel())
    m = b1 * m + (1 - b1) * grad
    s = b2 * s + (1 - b2) * grad**2
    w -= lr * np.sqrt(1 - b2**t) / (1 - b1**t) * m / (np.sqrt(s) + eps)
print("after ${steps} Adam steps: MSE =", mse(w.reshape(3, 3)))
print(w.reshape(3, 3).round(3))
`;

export interface TwoParams {
	which: number;
	kernels: Grid[];
	learningRate: number;
	steps: number;
}

/** The "Both edges (two kernels)" example: two kernels with ReLU, added, fitted to |Sobel x ⋆ image|. */
export const pythonTwo = ({ which, kernels, learningRate, steps }: TwoParams) => `import io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

${loadDigitsPython}

# Six handwritten digits as 14x14 grey values (0-16), scaled to 0-1:
# the first image of each of these labels in the 600 digits
X, y = load_digits14()
labels = ${JSON.stringify(DIGIT_LABELS)}
digits = np.array([X[np.argmax(y == label)] for label in labels]).reshape(6, 14, 14) / 16

# The target: the strength of vertical edges, whichever way they go
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
targets = np.array([np.abs(correlate2d(d, sobel_x, mode="valid")) for d in digits])

# Your two kernels; each one is followed by ReLU, and the second layer adds the two maps
kernels = np.array([${kernels.map(rows).join(', ')}], dtype=float)

def output(img, ks):
    return sum(np.maximum(correlate2d(img, k, mode="valid"), 0) for k in ks)

def mse(ks):
    return np.mean([(output(d, ks) - t) ** 2 for d, t in zip(digits, targets)])

print("your two kernels: MSE =", round(mse(kernels), 4))

# One kernel is not enough: the best linear kernel (least squares on all 3x3 windows)
A = np.vstack([
    np.array([d[r:r + 3, c:c + 3].ravel() for r in range(12) for c in range(12)]) for d in digits
])
best, *_ = np.linalg.lstsq(A, targets.ravel(), rcond=None)
print("best single kernel (no ReLU): MSE =", round(np.mean((A @ best - targets.ravel()) ** 2), 4))

# The algorithm: Adam on all 18 weights from your kernels. ReLU passes the gradient only where
# its input is positive. (scikit-learn's form of Adam, bias correction folded into the step size)
lr, b1, b2, eps = ${num(learningRate)}, 0.9, 0.999, 1e-8
w, m, s = kernels.reshape(2, 9).copy(), np.zeros((2, 9)), np.zeros((2, 9))
for t in range(1, ${steps} + 1):
    z = A @ w.T                                   # one column per kernel
    e = np.maximum(z, 0).sum(axis=1) - targets.ravel()
    grad = 2 / len(A) * ((e[:, None] * (z > 0)).T @ A)
    m = b1 * m + (1 - b1) * grad
    s = b2 * s + (1 - b2) * grad**2
    w -= lr * np.sqrt(1 - b2**t) / (1 - b1**t) * m / (np.sqrt(s) + eps)
fitted = w.reshape(2, 3, 3)
print("after ${steps} Adam steps: MSE =", mse(fitted))
print(np.array2string(fitted.round(3), suppress_small=True))

img = digits[${which}]
fig, axes = plt.subplots(1, 5, figsize=(12, 2.8))
for ax, (name, m_) in zip(axes, [
    ("image", img),
    ("kernel 1 after ReLU", np.maximum(correlate2d(img, fitted[0], mode="valid"), 0)),
    ("kernel 2 after ReLU", np.maximum(correlate2d(img, fitted[1], mode="valid"), 0)),
    ("sum (output)", output(img, fitted)),
    ("target", targets[${which}]),
]):
    ax.imshow(m_, cmap="gray_r" if name == "image" else "Oranges")
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.show()
`;
