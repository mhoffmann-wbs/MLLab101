import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';
import type { FrameworkCode } from '#lib/python/frameworks.ts';

export interface Params {
	learningRate: number;
	batchSize: number;
	patience: number;
	/** The epoch you stopped at in You mode, or null if you have not stopped a run. */
	yourStop: number | null;
}

const num = (v: number) => String(Number(v.toPrecision(6)));

/** `[x1, x2, label]` rows, five to a line, as the exact numbers the app shows. */
function rows(name: string, points: LabeledPoint[]): string {
	const lines: string[] = [];
	for (let i = 0; i < points.length; i += 5)
		lines.push(
			'    ' +
				points
					.slice(i, i + 5)
					.map((p) => `[${p.x1}, ${p.x2}, ${p.label}],`)
					.join(' ')
		);
	return `${name} = np.array([\n${lines.join('\n')}\n])`;
}

const data = () => `# --- The data: the same spots as in the app: x1, x2, flooded (1) or dry (0) ---
${rows('train', tidalTrain)}
${rows('val', tidalVal)}
X_train, y_train = train[:, :2], train[:, 2:]  # 60 spots to learn from ...
X_val, y_val = val[:, :2], val[:, 2:]          # ... and 200 the net never trains on`;

const start = () => `# --- The random start: the app's generator (mulberry32) and Glorot weights ---
def mulberry32(seed):
    state = seed & 0xFFFFFFFF
    def imul(a, b):
        return (a * b) & 0xFFFFFFFF
    def next_float():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return next_float

def glorot(sizes, next_float):
    params = []  # W1, b1, W2, b2, ... (W is fan_in x fan_out)
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(6 / (fan_in + fan_out))
        draw = lambda: (2 * next_float() - 1) * bound
        params.append(np.array([[draw() for _ in range(fan_out)] for _ in range(fan_in)]))
        params.append(np.array([draw() for _ in range(fan_out)]))
    return params

start = glorot([2, 24, 24, 1], mulberry32(3))`;

const settings = (p: Params) => `LEARNING_RATE = ${num(p.learningRate)}
BATCH_SIZE = ${p.batchSize}  # ${p.batchSize === 60 ? 'all 60 spots: one update per epoch' : `${60 / p.batchSize} updates per epoch, batches in a fixed order`}
PATIENCE = ${p.patience}
EPOCHS = 300
YOUR_STOP = ${p.yourStop ?? 'None'}  # the epoch you stopped at in the app (None: you have not)`;

function numpy(p: Params): string {
	return `import numpy as np
import matplotlib.pyplot as plt

${data()}

${start()}

${settings(p)}

# --- The network, from scratch: 2 -> 24 -> 24 -> 1, ReLU inside, sigmoid at the end ---
def forward(params, X):
    acts = [X]
    for i in range(0, len(params), 2):
        z = acts[-1] @ params[i] + params[i + 1]
        last = i == len(params) - 2
        acts.append(1 / (1 + np.exp(-z)) if last else np.maximum(z, 0))
    return acts

EPS = np.finfo(float).eps  # scikit-learn clips probabilities to [EPS, 1 - EPS]

def log_loss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def accuracy(p, y):
    return np.mean((p > 0.5) == y)

def gradients(params, X, y):
    # backpropagation: delta = p - y at the output, averaged over the batch
    acts = forward(params, X)
    delta = (acts[-1] - y) / len(X)
    grads = []
    for i in reversed(range(0, len(params), 2)):
        grads = [acts[i // 2].T @ delta, delta.sum(axis=0)] + grads
        if i > 0:  # hand delta down through the weights and the ReLU
            delta = (delta @ params[i].T) * (acts[i // 2] > 0)
    return grads

# --- Adam, as scikit-learn writes it (t counts updates, over all epochs) ---
def adam_update(params, grads, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    lr_t = lr * np.sqrt(1 - b2**t) / (1 - b1**t)
    for k, g in enumerate(grads):
        m[k] = b1 * m[k] + (1 - b1) * g
        v[k] = b2 * v[k] + (1 - b2) * g * g
        params[k] -= lr_t * m[k] / (np.sqrt(v[k]) + eps)

# --- Train for all 300 epochs and keep the net after each one, so the plot can show
# --- what happens after the stop (a real script would break out of the loop there)
params = [w.copy() for w in start]
m = [np.zeros_like(w) for w in params]
v = [np.zeros_like(w) for w in params]
nets = [[w.copy() for w in params]]  # epoch 0 is the untrained start
t = 0
for epoch in range(EPOCHS):
    for s in range(0, len(X_train), BATCH_SIZE):
        t += 1
        grads = gradients(params, X_train[s : s + BATCH_SIZE], y_train[s : s + BATCH_SIZE])
        adam_update(params, grads, m, v, t, LEARNING_RATE)
    nets.append([w.copy() for w in params])
train_loss = [log_loss(forward(n, X_train)[-1], y_train) for n in nets]
val_loss = [log_loss(forward(n, X_val)[-1], y_val) for n in nets]

# --- Early stopping on the validation loss, restoring the best epoch (Keras' EarlyStopping) ---
def early_stopping(val, patience):
    best, best_loss, wait = 0, np.inf, 0
    for e in range(1, len(val)):  # epoch 0, the untrained start, is never monitored
        if val[e] < best_loss:
            best, best_loss, wait = e, val[e], 0
        else:
            wait += 1
            if wait >= patience:
                return best, e
    return best, None  # no stop within the epoch budget

kept, stop = early_stopping(val_loss, PATIENCE)
hindsight = int(np.argmin(val_loss))
p_val = forward(nets[kept], X_val)[-1]
print(f"patience {PATIENCE}: " + (f"stops after epoch {stop}" if stop else f"no stop within {EPOCHS} epochs"))
print(f"kept epoch {kept}: train loss {train_loss[kept]:.4f}, val loss {val_loss[kept]:.4f}, "
      f"val accuracy {accuracy(p_val, y_val):.3f}")
print(f"best epoch in hindsight: {hindsight} (val loss {val_loss[hindsight]:.4f})")
if YOUR_STOP is not None:
    print(f"your stop, epoch {YOUR_STOP}: val loss {val_loss[YOUR_STOP]:.4f}")

plt.plot(train_loss, "--", label="training loss")
plt.plot(val_loss, label="validation loss")
plt.axvline(stop or EPOCHS, color="gray", linestyle=":", label="early stopping")
plt.scatter([kept], [val_loss[kept]], zorder=3, label="kept epoch")
if YOUR_STOP is not None:
    plt.axvline(YOUR_STOP, color="green", label="your stop")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
}

function pytorch(p: Params): string {
	return `import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)  # the app computes in float64

${data()}

${start()}

${settings(p)}

# --- The network: 2 -> 24 -> 24 -> 1; BCEWithLogitsLoss applies the sigmoid itself ---
model = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 1))
linears = [layer for layer in model if isinstance(layer, nn.Linear)]
with torch.no_grad():
    for layer, W, b in zip(linears, start[0::2], start[1::2]):
        layer.weight.copy_(torch.tensor(W.T))  # PyTorch stores weights as out x in
        layer.bias.copy_(torch.tensor(b))

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-8)
X_train, y_train, X_val, y_val = map(torch.tensor, (X_train, y_train, X_val, y_val))

def evaluate(X, y):
    with torch.no_grad():
        logits = model(X)
        return loss_fn(logits, y).item(), ((logits > 0) == y).double().mean().item()

# --- Train with batches in a fixed order; stop early and keep the best weights ---
train_loss, val_loss = [evaluate(X_train, y_train)[0]], [evaluate(X_val, y_val)[0]]
best_loss, best_epoch, best_state, wait, stop = float("inf"), 0, None, 0, None
for epoch in range(1, EPOCHS + 1):
    for s in range(0, len(X_train), BATCH_SIZE):
        optimizer.zero_grad()
        loss_fn(model(X_train[s : s + BATCH_SIZE]), y_train[s : s + BATCH_SIZE]).backward()
        optimizer.step()
    train_loss.append(evaluate(X_train, y_train)[0])
    val_loss.append(evaluate(X_val, y_val)[0])
    if stop is None:
        if val_loss[-1] < best_loss:
            best_loss, best_epoch, wait = val_loss[-1], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                stop = epoch
    # train on only as far as the stop, or as far as your own stop if that is later
    if stop is not None and epoch >= (YOUR_STOP or 0):
        break

print(f"patience {PATIENCE}: " + (f"stops after epoch {stop}" if stop else f"no stop within {EPOCHS} epochs"))
model.load_state_dict(best_state)  # restore the best weights
val_acc = evaluate(X_val, y_val)[1]
print(f"kept epoch {best_epoch}: train loss {evaluate(X_train, y_train)[0]:.4f}, "
      f"val loss {best_loss:.4f}, val accuracy {val_acc:.3f}")
if YOUR_STOP is not None:
    print(f"your stop, epoch {YOUR_STOP}: val loss {val_loss[YOUR_STOP]:.4f}")

plt.plot(train_loss, "--", label="training loss")
plt.plot(val_loss, label="validation loss")
plt.axvline(len(val_loss) - 1, color="gray", linestyle=":", label="end of training")
plt.scatter([best_epoch], [best_loss], zorder=3, label="kept epoch")
if YOUR_STOP is not None:
    plt.axvline(YOUR_STOP, color="green", label="your stop")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
}

function keras(p: Params): string {
	return `import numpy as np
import keras
import matplotlib.pyplot as plt

keras.backend.set_floatx("float64")  # the app computes in float64

${data()}

${start()}

${settings(p)}

def build():
    # 2 -> 24 -> 24 -> 1 with the app's start weights (Keras kernels are in x out, like ours)
    model = keras.Sequential([
        keras.Input(shape=(2,)),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.set_weights(start)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE, epsilon=1e-8),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    return model

# --- Train with batches in a fixed order; stop early and keep the best weights ---
model = build()
early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
history = model.fit(
    X_train, y_train, batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=False,
    validation_data=(X_val, y_val), callbacks=[early], verbose=0,
).history

stop = early.stopped_epoch + 1 if early.stopped_epoch > 0 else None  # Keras counts epochs from 0
print(f"patience {PATIENCE}: " + (f"stops after epoch {stop}" if stop else f"no stop within {EPOCHS} epochs"))
train_loss, _ = model.evaluate(X_train, y_train, verbose=0)[:2]  # of the restored weights
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)[:2]
print(f"kept epoch {early.best_epoch + 1}: train loss {train_loss:.4f}, "
      f"val loss {val_loss:.4f}, val accuracy {val_acc:.3f}")
if YOUR_STOP is not None:
    # the run above ended at the stop, so train a second one just as far as your epoch
    yours = build().fit(
        X_train, y_train, batch_size=BATCH_SIZE, epochs=YOUR_STOP, shuffle=False,
        validation_data=(X_val, y_val), verbose=0,
    ).history
    print(f"your stop, epoch {YOUR_STOP}: val loss {yours['val_loss'][-1]:.4f}")

# Keras reports the training loss as a running mean over each epoch's batches
plt.plot(range(1, len(history["loss"]) + 1), history["loss"], "--", label="training loss (running mean)")
plt.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label="validation loss")
plt.scatter([early.best_epoch + 1], [val_loss], zorder=3, label="kept epoch")
if YOUR_STOP is not None:
    plt.axvline(YOUR_STOP, color="green", label="your stop")
plt.ylim(0, 1.5)
plt.xlabel("epoch")
plt.ylabel("log loss")
plt.legend()
plt.show()
`;
}

export const python = (p: Params): FrameworkCode => ({
	numpy: numpy(p),
	pytorch: pytorch(p),
	keras: keras(p)
});
