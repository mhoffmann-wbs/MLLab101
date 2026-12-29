const quoted = (xs: readonly string[]) => xs.map((s) => `"${s}"`).join(', ');

const districtData = (sizes: number[], districts: string[], rents: number[]) =>
	`# The flats shown above: living area (m²), district, monthly rent (€)
size = np.array([${sizes.join(', ')}])
district = np.array([${quoted(districts)}])
rent = np.array([${rents.join(', ')}])`;

export interface OrdinalParams {
	sizes: number[];
	districts: string[];
	rents: number[];
	/** Your order: the first district gets code 0. */
	order: readonly string[];
}

export const pythonOrdinal = ({
	sizes,
	districts,
	rents,
	order
}: OrdinalParams) => `import itertools

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder

${districtData(sizes, districts, rents)}

def fit_order(order):
    """rent ~ size + code, where the codes 0, 1, 2, 3 follow the given order: (R², weight of the code)."""
    enc = OrdinalEncoder(categories=[list(order)])
    code = enc.fit_transform(district.reshape(-1, 1))
    X = np.column_stack([size, code])
    model = LinearRegression().fit(X, rent)
    return model.score(X, rent), model.coef_[1]

# Without categories=..., OrdinalEncoder sorts the names alphabetically
print("alphabetical:", OrdinalEncoder().fit(district.reshape(-1, 1)).categories_[0].tolist())

your_order = [${quoted(order)}]
print(f"your order {your_order}: R² = {fit_order(your_order)[0]:.3f}")

# The algorithm: try all 24 orders and keep the best. An order and its reverse score the same;
# on a tie, prefer the one whose code has a positive weight (cheapest district = 0).
scores = {order: fit_order(order) for order in itertools.permutations(sorted(set(district)))}
best = max(scores, key=lambda o: (round(scores[o][0], 9), scores[o][1] > 0))
print(f"best order {[str(d) for d in best]}: R² = {scores[best][0]:.3f}")
`;

export interface OneHotParams {
	sizes: number[];
	districts: string[];
	rents: number[];
	categories: string[];
	/** Your lines: rent at `pivot` m² per district, and one shared slope. */
	pivot: number;
	slope: number;
	levels: Record<string, number>;
	drop: 'none' | 'first';
}

export const pythonOneHot = ({
	sizes,
	districts,
	rents,
	categories,
	pivot,
	slope,
	levels,
	drop
}: OneHotParams) => {
	const dict = categories.map((c) => `"${c}": ${levels[c]}`).join(', ');
	return `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

${districtData(sizes, districts, rents)}
categories = [${quoted(categories)}]

# Your lines: one level per district (rent of a ${pivot} m² flat) and one shared slope
level = {${dict}}
slope = ${slope}
pred = np.array([level[d] for d in district]) + slope * (size - ${pivot})
print(f"your lines: RMSE = {mean_squared_error(rent, pred) ** 0.5:.1f} €")

# One-hot encoding: one 0/1 column per district${drop === 'first' ? ' (the first district is dropped and becomes the baseline)' : ''}
enc = OneHotEncoder(categories=[categories], drop=${drop === 'first' ? '"first"' : 'None'}, sparse_output=False)
Z = enc.fit_transform(district.reshape(-1, 1))
print(enc.get_feature_names_out(["district"]))
print(Z[:3])
X = np.column_stack([size, Z])
model = LinearRegression().fit(X, rent)
rmse = mean_squared_error(rent, model.predict(X)) ** 0.5
print(f"one-hot: RMSE = {rmse:.1f} €, R² = {model.score(X, rent):.3f}")
print(f"intercept = {model.intercept_:.0f}, size = {model.coef_[0]:.2f}")
for name, coef in zip(enc.get_feature_names_out(["district"]), model.coef_[1:]):
    print(f"  {name}: {coef:+.0f}")
`;
};

export interface TargetParams {
	sizes: number[];
	streets: string[];
	rents: number[];
	trainSize: number;
	smooth: number | 'auto';
	crossFit: boolean;
}

export const pythonTarget = ({
	sizes,
	streets,
	rents,
	trainSize,
	smooth,
	crossFit
}: TargetParams) => `import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

# The flats above: living area (m²), street, rent (€). The first ${trainSize} are the training set.
size = np.array([${sizes.join(', ')}])
street = np.array([${quoted(streets)}]).reshape(-1, 1)
rent = np.array([${rents.join(', ')}])
tr, te = slice(0, ${trainSize}), slice(${trainSize}, None)

def report(name, Z_train, Z_test):
    X_train = np.column_stack([size[tr], Z_train])
    X_test = np.column_stack([size[te], Z_test])
    model = LinearRegression().fit(X_train, rent[tr])
    print(f"{name:30s} R² train {model.score(X_train, rent[tr]):.3f}, test {model.score(X_test, rent[te]):.3f}")

report("size only", np.empty((${trainSize}, 0)), np.empty((len(rent) - ${trainSize}, 0)))

oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(street[tr])
report(f"one-hot ({len(oh.categories_[0])} columns)", oh.transform(street[tr]), oh.transform(street[te]))

# 5 consecutive folds without shuffling. scikit-learn 1.9+ takes the splitter as cv;
# older versions (as in the browser) take cv=5 with shuffle=False. Both give the same folds.
if tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 9):
    folds = {"cv": KFold(5)}
else:
    folds = {"cv": 5, "shuffle": False}

# The rents are whole numbers, so tell the encoder the target is continuous
def encoder(smooth):
    return TargetEncoder(smooth=smooth, target_type="continuous", **folds)

# Your choice: smoothing ${smooth === 'auto' ? '"auto"' : smooth}, ${crossFit ? 'training rows encoded out-of-fold (fit_transform)' : 'training rows encoded in-sample (fit, then transform: leaks)'}
enc = encoder(${smooth === 'auto' ? '"auto"' : `${smooth}.0`})
${
	crossFit
		? 'Z_train = enc.fit_transform(street[tr], rent[tr])'
		: 'Z_train = enc.fit(street[tr], rent[tr]).transform(street[tr])'
}
report("your target encoding", Z_train, enc.transform(street[te]))

# The algorithm: TargetEncoder's defaults, cross-fitted
enc = encoder("auto")
report("TargetEncoder (auto, 5 folds)", enc.fit_transform(street[tr], rent[tr]), enc.transform(street[te]))
print("first five streets:", {str(c): round(float(v)) for c, v in zip(enc.categories_[0][:5], enc.encodings_[0][:5])})
`;

export type EnergyEncoder = 'onehot' | 'minfreq' | 'ordinal';

interface EnergyRow {
	size: number;
	energy: string;
	rent: number;
}

export interface EnergyParams {
	train: EnergyRow[];
	test: EnergyRow[];
	classes: readonly string[];
	/** Your lines: rent at `pivot` m² per class, and one shared slope. */
	pivot: number;
	slope: number;
	levels: Record<string, number>;
}

export const pythonOneHotEnergy = ({
	train,
	test,
	classes,
	pivot,
	slope,
	levels
}: EnergyParams) => {
	const cols = (rows: EnergyRow[], set: string) =>
		`size_${set} = np.array([${rows.map((r) => r.size).join(', ')}])
energy_${set} = np.array([${quoted(rows.map((r) => r.energy))}]).reshape(-1, 1)
rent_${set} = np.array([${rows.map((r) => r.rent).join(', ')}])`;
	const dict = classes.map((c) => `"${c}": ${levels[c]}`).join(', ');
	return `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

classes = [${quoted(classes)}]

# Training flats: living area (m²), energy class, rent (€)
${cols(train, 'train')}

# Test flats
${cols(test, 'test')}

def rmse(y_true, pred):
    return mean_squared_error(y_true, pred) ** 0.5

# Your lines: one level per class (rent of a ${pivot} m² flat) and one shared slope
level = {${dict}}
slope = ${slope}
def yours(size, energy):
    return np.array([level[e] for e in energy.ravel()]) + slope * (size - ${pivot})
train_rmse = rmse(rent_train, yours(size_train, energy_train))
test_rmse = rmse(rent_test, yours(size_test, energy_test))
print(f"{'your lines':28s} RMSE train {train_rmse:5.1f}, test {test_rmse:5.1f}")

encoders = {
    "one-hot": OneHotEncoder(categories=[classes], sparse_output=False),
    "one-hot, min_frequency=3": OneHotEncoder(categories=[classes], min_frequency=3, sparse_output=False),
    "ordinal A-G": OrdinalEncoder(categories=[classes]),
}
for name, enc in encoders.items():
    X_train = np.column_stack([size_train, enc.fit_transform(energy_train)])
    X_test = np.column_stack([size_test, enc.transform(energy_test)])
    model = LinearRegression().fit(X_train, rent_train)
    train_rmse = rmse(rent_train, model.predict(X_train))
    test_rmse = rmse(rent_test, model.predict(X_test))
    print(f"{name:28s} RMSE train {train_rmse:5.1f}, test {test_rmse:5.1f}")

# min_frequency=3 groups every class with fewer than 3 training flats into one column
print(encoders["one-hot, min_frequency=3"].get_feature_names_out(["energy"]))
`;
};
