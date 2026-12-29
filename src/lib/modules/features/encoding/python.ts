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

export type EnergyEncoder = 'onehot' | 'ordinal';

interface EnergyRow {
	size: number;
	energy: string;
	rent: number;
}

export interface EnergyParams {
	train: EnergyRow[];
	test: EnergyRow[];
	classes: readonly string[];
	/** Your order: the first class gets code 0. */
	order: readonly string[];
}

export const pythonOrdinalEnergy = ({ train, test, classes, order }: EnergyParams) => {
	const cols = (rows: EnergyRow[], set: string) =>
		`size_${set} = np.array([${rows.map((r) => r.size).join(', ')}])
energy_${set} = np.array([${quoted(rows.map((r) => r.energy))}]).reshape(-1, 1)
rent_${set} = np.array([${rows.map((r) => r.rent).join(', ')}])`;
	return `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# Training flats: living area (m²), energy class, rent (€)
${cols(train, 'train')}

# Test flats
${cols(test, 'test')}

def report(name, enc):
    X_train = np.column_stack([size_train, enc.fit_transform(energy_train)])
    X_test = np.column_stack([size_test, enc.transform(energy_test)])
    model = LinearRegression().fit(X_train, rent_train)
    train_rmse = mean_squared_error(rent_train, model.predict(X_train)) ** 0.5
    test_rmse = mean_squared_error(rent_test, model.predict(X_test)) ** 0.5
    print(f"{name:26s} RMSE train {train_rmse:5.1f}, test {test_rmse:5.1f}")

# Your order: the first class gets code 0
report("your order", OrdinalEncoder(categories=[[${quoted(order)}]]))

# The algorithm: the order the labels give, A (best) to G
report("OrdinalEncoder, A-G", OrdinalEncoder(categories=[[${quoted(classes)}]]))

# For comparison: one column per class, A and G fitted to one flat each
report("one-hot", OneHotEncoder(categories=[[${quoted(classes)}]], sparse_output=False))
`;
};

interface RareRow {
	size: number;
	district: string;
	rent: number;
}

export interface RareParams {
	train: RareRow[];
	test: RareRow[];
	/** Districts that keep their own column in your encoder; the rest go to "other". */
	own: readonly string[];
	minFrequency: number;
	handleUnknown: 'error' | 'ignore' | 'infrequent_if_exist';
}

export const pythonOneHotRare = ({ train, test, own, minFrequency, handleUnknown }: RareParams) => {
	const cols = (rows: RareRow[], set: string) =>
		`size_${set} = np.array([${rows.map((r) => r.size).join(', ')}])
district_${set} = np.array([${quoted(rows.map((r) => r.district))}]).reshape(-1, 1)
rent_${set} = np.array([${rows.map((r) => r.rent).join(', ')}])`;
	return `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import OneHotEncoder

# Training flats: living area (m²), district, rent (€)
${cols(train, 'train')}

# Test flats (Newfield never appears in training)
${cols(test, 'test')}

def report(name, enc, d_train=district_train, d_test=district_test):
    X_train = np.column_stack([size_train, enc.fit_transform(d_train)])
    model = LinearRegression().fit(X_train, rent_train)
    train_rmse = mean_squared_error(rent_train, model.predict(X_train)) ** 0.5
    try:
        X_test = np.column_stack([size_test, enc.transform(d_test)])
    except ValueError as err:
        print(f"{name:52s} RMSE train {train_rmse:5.1f}, test: {err}")
        return
    test_rmse = mean_squared_error(rent_test, model.predict(X_test)) ** 0.5
    print(f"{name:52s} RMSE train {train_rmse:5.1f}, test {test_rmse:5.1f}")

# Your encoder: these districts keep their own column, all others (also unknown ones) become "other"
own = [${quoted(own)}]
def group(d):
    return np.array([x if x in own else "other" for x in d.ravel()]).reshape(-1, 1)
report("yours", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
       group(district_train), group(district_test))

# The algorithm: rare districts (fewer than min_frequency flats) share one "infrequent" column
enc = OneHotEncoder(min_frequency=${minFrequency}, handle_unknown="${handleUnknown}", sparse_output=False)
report("min_frequency=${minFrequency}, handle_unknown=${handleUnknown}", enc)
print(enc.get_feature_names_out(["district"]))
`;
};

interface CyclicalParams {
	train: { hour: number; temp: number }[];
	test: { hour: number; temp: number }[];
	level: number;
	wSin: number;
	wCos: number;
}

export const pythonCyclical = ({
	train,
	test,
	level,
	wSin,
	wCos
}: CyclicalParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder

# Training readings at random hours of three days, and two full test days (hour of day, °C)
hour = np.array(${JSON.stringify(train.map((r) => r.hour))})
temp = np.array(${JSON.stringify(train.map((r) => r.temp))})
hour_test = np.array(${JSON.stringify(test.map((r) => r.hour))})
temp_test = np.array(${JSON.stringify(test.map((r) => r.temp))})

def sin_cos(h, period=24):
    """Each hour as a point on a circle: 23 and 0 are neighbours."""
    angle = 2 * np.pi * h / period
    return np.column_stack([np.sin(angle), np.cos(angle)])

one_hot = OneHotEncoder(categories=[list(range(24))], sparse_output=False)
encodings = {
    "raw hour": lambda h: h.reshape(-1, 1),
    "one-hot": lambda h: one_hot.fit_transform(h.reshape(-1, 1)),
    "sin & cos": sin_cos,
}
for name, encode in encodings.items():
    model = LinearRegression().fit(encode(hour), temp)
    rmse = root_mean_squared_error(temp_test, model.predict(encode(hour_test)))
    print(f"{name:10s} {encode(hour).shape[1]:2d} columns  test RMSE {rmse:.2f} °C")

# Your model: level + w_sin * sin + w_cos * cos
level, w_sin, w_cos = ${level}, ${wSin}, ${wCos}
yours = level + sin_cos(hour_test) @ [w_sin, w_cos]
print(f"your arrow    2 columns  test RMSE {root_mean_squared_error(temp_test, yours):.2f} °C")

# The fitted weights as an arrow: direction = warmest hour, length = swing
fit = LinearRegression().fit(sin_cos(hour), temp)
w_s, w_c = fit.coef_
peak = (np.arctan2(w_s, w_c) % (2 * np.pi)) / (2 * np.pi) * 24
print(f"least squares: warmest at {peak:.2f} h, ±{np.hypot(w_s, w_c):.2f} °C around {fit.intercept_:.2f} °C")

grid = np.linspace(0, 48, 961)
plt.scatter(np.arange(48), temp_test, facecolors="none", edgecolors="C0", label="test days")
for name, encode in encodings.items():
    h = grid % 24 if name != "one-hot" else np.floor(grid % 24).astype(int)
    model = LinearRegression().fit(encode(hour), temp)
    plt.plot(grid, model.predict(encode(h)), label=name)
plt.axvline(24, color="grey", linestyle="--")
plt.xlabel("hours over two days")
plt.ylabel("°C")
plt.legend()
plt.show()
`;

interface HashingParams {
	sizes: number[];
	streets: string[];
	rents: number[];
	trainSize: number;
	nFeatures: number;
	alternateSign: boolean;
	alpha: number;
}

export const pythonHashing = ({
	sizes,
	streets,
	rents,
	trainSize,
	nFeatures,
	alternateSign,
	alpha
}: HashingParams) => `import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import murmurhash3_32

# The flats above: living area (m²), street, rent (€). The first ${trainSize} are the training set.
size = np.array([${sizes.join(', ')}])
street = np.array([${quoted(streets)}])
rent = np.array([${rents.join(', ')}])
tr, te = slice(0, ${trainSize}), slice(${trainSize}, None)


def report(name, Z_train, Z_test):
    X_train = np.column_stack([size[tr], Z_train])
    X_test = np.column_stack([size[te], Z_test])
    model = Ridge(alpha=${alpha}).fit(X_train, rent[tr])
    print(f"{name:42s} R² train {model.score(X_train, rent[tr]):.3f}, test {model.score(X_test, rent[te]):.3f}")


def hashed(n_features, alternate_sign):
    """One column per bucket: no list of streets to store, new streets get a column too."""
    h = FeatureHasher(n_features=n_features, input_type="dict", alternate_sign=alternate_sign)
    rows = [{"street": s} for s in street]
    return h.transform(rows[tr]).toarray(), h.transform(rows[te]).toarray()


report("size only", np.empty((${trainSize}, 0)), np.empty((len(rent) - ${trainSize}, 0)))
oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(street[tr].reshape(-1, 1))
report(f"one-hot ({len(oh.categories_[0])} columns)", oh.transform(street[tr].reshape(-1, 1)),
       oh.transform(street[te].reshape(-1, 1)))
report("hashing, n_features=${nFeatures}, alternate_sign=${alternateSign ? 'True' : 'False'}", *hashed(${nFeatures}, ${alternateSign ? 'True' : 'False'}))

# Which streets share a column? The column is |murmurhash3_32("street=…")| mod n_features
n = ${nFeatures}
buckets = {}
for s in sorted(set(street[tr])):
    h = murmurhash3_32(f"street={s}", seed=0)
    buckets.setdefault(abs(h) % n, []).append(("-" if h < 0 else "") + s)
shared = {c: v for c, v in sorted(buckets.items()) if len(v) > 1}
print(f"{len(buckets)} of {n} columns used,", sum(map(len, shared.values())), "training streets share a column")
for c, v in list(shared.items())[:8]:
    print(f"  column {c}:", " ".join(v))

# Every number of columns, with and without the sign
for alt in (True, False):
    print("alternate_sign", alt, " ".join(f"{k}: {Ridge(alpha=${alpha}).fit(np.column_stack([size[tr], a]), rent[tr]).score(np.column_stack([size[te], b]), rent[te]):.3f}"
                                         for k in (4, 8, 16, 32, 64, 128, 256, 1024) for a, b in [hashed(k, alt)]))
`;

export interface NativeParams {
	districts: readonly string[];
	train: { size: number; district: number; rent: number }[];
	test: { size: number; district: number; rent: number }[];
	/** Your first question: the districts that go left. */
	left: string[];
	maxLeafNodes: number;
}

/** Ordinal codes, one-hot and native categorical splits in HistGradientBoostingRegressor. */
export const pythonNative = ({ districts, train, test, left, maxLeafNodes }: NativeParams) => {
	const col = (rows: NativeParams['train'], k: 'size' | 'district' | 'rent') =>
		rows.map((r) => r[k]).join(', ');
	return `import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

districts = [${quoted(districts)}]
# The flats above: living area (m²), district code (alphabetical, 0 = ${districts[0]}), rent (€)
size_tr = np.array([${col(train, 'size')}])
code_tr = np.array([${col(train, 'district')}])
rent_tr = np.array([${col(train, 'rent')}])
size_te = np.array([${col(test, 'size')}])
code_te = np.array([${col(test, 'district')}])
rent_te = np.array([${col(test, 'rent')}])

# 1. The first question about the district: share of the squared error it removes
resid = rent_tr - rent_tr.mean()
sst = (resid ** 2).sum()


def removed(go_left):
    l = np.isin(code_tr, go_left)
    return (resid[l].sum() ** 2 / l.sum() + resid[~l].sum() ** 2 / (~l).sum()) / sst


def allowed(go_left):
    """scikit-learn asks a question only with min_samples_leaf = 20 flats on each side."""
    l = np.isin(code_tr, go_left)
    return min(l.sum(), (~l).sum()) >= 20


yours = [districts.index(d) for d in [${quoted(left)}]]
if 0 < len(yours) < len(districts):
    print(f"your question:          {removed(yours):.1%}", "" if allowed(yours) else "(fewer than 20 flats on one side)")
print(f"best cut of the codes:  {max(removed(list(range(c))) for c in range(1, 12) if allowed(list(range(c)))):.1%}")
print(f"best one-vs-rest:       {max(removed([c]) for c in range(12) if allowed([c])):.1%}")
# Native: sort districts by their (smoothed) mean residual, then try the cuts of that sorted list
stats = [(resid[code_tr == c].sum() / ((code_tr == c).sum() + 10), c) for c in range(12)]
order = [c for _, c in sorted(stats, reverse=True)]
best = max((order[:k] for k in range(1, 12)), key=removed)
print(f"native split:           {removed(best):.1%}  left:", ", ".join(districts[c] for c in best))

# 2. The whole model: 100 trees with at most ${maxLeafNodes} leaves each
one_hot = lambda codes: (codes[:, None] == np.arange(12)).astype(float)
encodings = {
    "ordinal codes": (np.column_stack([size_tr, code_tr]), np.column_stack([size_te, code_te]), None),
    "one-hot": (np.column_stack([size_tr, one_hot(code_tr)]), np.column_stack([size_te, one_hot(code_te)]), None),
    "native categorical": (np.column_stack([size_tr, code_tr]), np.column_stack([size_te, code_te]), [False, True]),
}
for name, (X_tr, X_te, cat) in encodings.items():
    model = HistGradientBoostingRegressor(max_leaf_nodes=${maxLeafNodes}, categorical_features=cat).fit(X_tr, rent_tr)
    staged = [r2_score(rent_te, p) for p in model.staged_predict(X_te)]
    print(f"{name:20s} test R² after 10 / 25 / 100 trees: {staged[9]:.3f} / {staged[24]:.3f} / {staged[99]:.3f}")
`;
};
