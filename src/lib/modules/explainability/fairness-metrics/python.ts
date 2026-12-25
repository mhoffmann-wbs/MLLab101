import { LOAN_MODEL, pythonPreamble } from '../model.ts';

export interface Params {
	/** Your thresholds for group A and group B. */
	thresholds: [number, number];
}

export const python = ({
	thresholds
}: Params) => `${pythonPreamble(['from sklearn.metrics import confusion_matrix'])}
# Approve when P(repaid) >= the threshold of the applicant's group (0 = A, 1 = B).
# The model never sees the group; only the threshold differs.
threshold_a, threshold_b = ${thresholds[0]}, ${thresholds[1]}
proba = model.predict_proba(X_test)[:, 1]
group = test["group"].to_numpy()
y = y_test.to_numpy()
pred = (proba >= np.where(group == 1, threshold_b, threshold_a)).astype(int)

# Rates per group from the confusion matrix. (In a normal install,
# fairlearn.metrics.MetricFrame computes the same table.)
rows = {}
for g, name in [(0, "A"), (1, "B")]:
    m = group == g
    tn, fp, fn, tp = confusion_matrix(y[m], pred[m], labels=[0, 1]).ravel()
    rows[name] = {
        "n": m.sum(),
        "base rate": (tp + fn) / m.sum(),
        "approval rate": (tp + fp) / m.sum(),
        "TPR": tp / (tp + fn),
        "FPR": fp / (fp + tn),
        "precision": tp / (tp + fp) if tp + fp else np.nan,
    }
table = pd.DataFrame(rows)
print(table.round(3))

# The three gaps (B - A); a gap within +-0.05 counts as fair here
gaps = table["B"] - table["A"]
print("\\ndemographic parity (approval rate):", round(gaps["approval rate"], 3))
print("equal opportunity (TPR):           ", round(gaps["TPR"], 3))
print("predictive parity (precision):     ", round(gaps["precision"], 3))
print("accuracy:", round((pred == y).mean(), 3))

# Proxy: the share of group B per district, over all 360 applications
print("\\nshare of group B per district:")
print(df.groupby("district")["group"].mean().round(3))

# Fairness through unawareness: refit without the district column, one threshold of 0.5
no_district = [f for f in features if f != "district"]
model2 = GradientBoostingClassifier(
    n_estimators=${LOAN_MODEL.nStages}, learning_rate=${LOAN_MODEL.learningRate}, max_depth=${LOAN_MODEL.maxDepth}, min_samples_leaf=${LOAN_MODEL.minSamplesLeaf}, random_state=0
).fit(train[no_district], y_train)
pred2 = (model2.predict_proba(test[no_district])[:, 1] >= 0.5).astype(int)
approve = pd.Series(pred2).groupby(group).mean()
print("\\nwithout district: approval rate A", round(approve[0], 3), "B", round(approve[1], 3),
      "gap", round(approve[1] - approve[0], 3), "accuracy", round((pred2 == y).mean(), 3))
`;
