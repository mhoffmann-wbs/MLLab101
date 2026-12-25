import type { ApplicationFeature } from '#lib/data/applications.ts';
import { PY_COLUMNS, pythonPreamble } from '../model.ts';

export interface Params {
	feature: ApplicationFeature;
	/** Grid indices of the handles of the sketch, and their heights (P(repaid)). */
	handleIdx: number[];
	sketch: number[];
}

export const python = ({ feature, handleIdx, sketch }: Params) => {
	const col = PY_COLUMNS[feature];
	const years = feature === 'yearsInJob';
	return `${pythonPreamble([
		'import matplotlib.pyplot as plt',
		'from sklearn.inspection import partial_dependence, PartialDependenceDisplay'
	])}
# One ICE line per training row and their average, the partial dependence. sklearn's default
# grid: 20 evenly spaced values between the 5th and 95th percentile of the feature.
feature = "${col}"
X_pd = X_train.astype(float)  # sklearn wants floating point columns here
result = partial_dependence(model, X_pd, [feature], kind="both", grid_resolution=20)
grid = result["grid_values"][0] if "grid_values" in result else result["values"][0]
ice = result["individual"][0]     # one row per applicant, one column per grid value
average = result["average"][0]    # the partial dependence
print(f"{ice.shape[0]} ICE lines, {ice.shape[1]} grid values")
print("grid:   ", np.round(grid, 2))
print("average:", np.round(average, 3))

# The same by hand: set the feature to v in every row, predict, average
by_hand = [model.predict_proba(X_pd.assign(**{feature: v}))[:, 1].mean() for v in grid]
print("largest difference to the by-hand average:", np.abs(average - by_hand).max())

# Your sketch: ${handleIdx.length} handles at these grid positions, interpolated at the whole grid
handle_idx = [${handleIdx.join(', ')}]
your_y = [${sketch.map((v) => v.toFixed(2)).join(', ')}]
your = np.interp(grid, grid[handle_idx], your_y)
print(f"your sketch: RMSD to the partial dependence = {np.sqrt(np.mean((your - average) ** 2)):.3f}")
${
	years
		? `
# Years in job cannot exceed age - 20, so part of every grid is impossible for young applicants
impossible = grid[None, :] > (X_train["age"].to_numpy()[:, None] - 20)
print(f"impossible ICE points: {impossible.mean():.1%}")
`
		: ''
}
fig, ax = plt.subplots()
PartialDependenceDisplay.from_estimator(
    model, X_pd, [feature], kind="both", grid_resolution=20, ax=ax,
    ice_lines_kw={"alpha": 0.15}, pd_line_kw={"color": "tab:orange", "linewidth": 3},
)
ax.plot(grid, your, "g--", label="your sketch")
ax.set_ylabel("P(repaid)")
ax.legend()
plt.show()
`;
};
