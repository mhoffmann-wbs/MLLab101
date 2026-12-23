export interface Params {
	sizes: number[];
	districts: string[];
	rents: number[];
	categories: string[];
	/** The reader's code per category. */
	codes: Record<string, number>;
	drop: 'none' | 'first';
}

export const python = ({ sizes, districts, rents, categories, codes, drop }: Params) => {
	const quoted = (xs: string[]) => xs.map((s) => `"${s}"`).join(', ');
	const dict = categories.map((c) => `"${c}": ${Number(codes[c].toFixed(2))}`).join(', ');
	return `import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder

# The flats shown above: living area (m²), district, monthly rent (€)
size = np.array([${sizes.join(', ')}])
district = np.array([${quoted(districts)}])
rent = np.array([${rents.join(', ')}])
categories = [${quoted(categories)}]

def report(name, X):
    model = LinearRegression().fit(X, rent)
    pred = model.predict(X)
    rmse = mean_squared_error(rent, pred) ** 0.5
    print(f"{name}: R² = {r2_score(rent, pred):.3f}, RMSE = {rmse:.0f} €")
    return model

report("size only", size.reshape(-1, 1))

# Your codes: one number per district, so one extra column
codes = {${dict}}
code = np.array([codes[d] for d in district])
report("your codes", np.column_stack([size, code]))

# One-hot encoding: one 0/1 column per district${drop === 'first' ? ' (the first district is dropped and becomes the baseline)' : ''}
enc = OneHotEncoder(categories=[categories], drop=${drop === 'first' ? '"first"' : 'None'}, sparse_output=False)
Z = enc.fit_transform(district.reshape(-1, 1))
print(enc.get_feature_names_out(["district"]))
print(Z[:3])
model = report("one-hot", np.column_stack([size, Z]))
print(f"intercept = {model.intercept_:.0f}, size = {model.coef_[0]:.2f}")
for name, coef in zip(enc.get_feature_names_out(["district"]), model.coef_[1:]):
    print(f"  {name}: {coef:+.0f}")
`;
};
