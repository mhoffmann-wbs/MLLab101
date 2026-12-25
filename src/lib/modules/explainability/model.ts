/**
 * The model every module of the explainability chapter explains: gradient boosting on the
 * loan applications (`#lib/data/applications.ts`). The settings reproduce scikit-learn
 * exactly: with min_samples_leaf = 10 no two features tie for a split, so sklearn's random
 * tie-breaking never kicks in and `GradientBoostingClassifier(..., random_state=0)` grows the
 * same trees as `fitBoosting` here.
 */
import {
	APPLICATION_FEATURES,
	applicationMatrix,
	applicationSplit,
	type Application,
	type ApplicationFeature
} from '#lib/data/applications.ts';
import { boostPredict, fitBoosting, type Booster } from '#lib/ml/ensemble.ts';
import type { Predict } from '#lib/ml/explain.ts';
import type { Matrix } from '#lib/ml/linalg.ts';
import type { Lang } from '#lib/i18n/langs.ts';

export const LOAN_MODEL = { nStages: 100, learningRate: 0.1, maxDepth: 2, minSamplesLeaf: 10 };

export interface LoanModel {
	booster: Booster;
	train: Application[];
	test: Application[];
	Xtrain: Matrix;
	ytrain: number[];
	Xtest: Matrix;
	ytest: number[];
	/** P(repaid) for every row. */
	proba: Predict;
	/** 1 (approve) where P(repaid) ≥ 0.5. */
	classify: Predict;
}

let cached: LoanModel | undefined;

/** The fitted chapter model, fitted once per page load (about 0.1 s). */
export function loanModel(): LoanModel {
	if (cached) return cached;
	const { train, test } = applicationSplit();
	const tr = applicationMatrix(train);
	const te = applicationMatrix(test);
	const booster = fitBoosting(tr.X, tr.y, { loss: 'log_loss', ...LOAN_MODEL });
	const proba: Predict = (X) => X.map((r) => boostPredict(booster, r));
	cached = {
		booster,
		train,
		test,
		Xtrain: tr.X,
		ytrain: tr.y,
		Xtest: te.X,
		ytest: te.y,
		proba,
		classify: (X) => proba(X).map((p) => (p >= 0.5 ? 1 : 0))
	};
	return cached;
}

export const FEATURE_LABELS: Record<Lang, Record<ApplicationFeature, string>> = {
	en: {
		income: 'Income (k€/year)',
		debtRatio: 'Debt ratio (%)',
		yearsInJob: 'Years in job',
		age: 'Age',
		district: 'District',
		code: 'Application number'
	},
	de: {
		income: 'Einkommen (T€/Jahr)',
		debtRatio: 'Schuldenquote (%)',
		yearsInJob: 'Jahre im Job',
		age: 'Alter',
		district: 'Bezirk',
		code: 'Antragsnummer'
	}
};

/** Column names in the Python snippets. */
export const PY_COLUMNS: Record<ApplicationFeature | 'group' | 'repaid', string> = {
	income: 'income',
	debtRatio: 'debt_ratio',
	yearsInJob: 'years_in_job',
	age: 'age',
	district: 'district',
	code: 'application_no',
	group: 'group',
	repaid: 'repaid'
};

/**
 * The start of every Python snippet in the chapter: the 360 applications column by column,
 * the train/test split and the fitted model, which matches the app's to rounding error.
 * With `model: false` it stops after the split (for a module that fits its own model).
 */
export function pythonPreamble(
	extraImports: string[] = [],
	{ model = true }: { model?: boolean } = {}
): string {
	const { train, test } = loanModel();
	const all = [...train, ...test];
	const cols = [...APPLICATION_FEATURES, 'group', 'repaid'] as const;
	const data = `import numpy as np
import pandas as pd
${model ? 'from sklearn.ensemble import GradientBoostingClassifier\n' : ''}${extraImports.join('\n')}${extraImports.length ? '\n' : ''}
# 360 past loan applications, as in the app; the first ${train.length} train the model, the rest test it
df = pd.DataFrame({
${cols.map((c) => `    "${PY_COLUMNS[c]}": [${all.map((a) => a[c]).join(', ')}],`).join('\n')}
})
features = [${APPLICATION_FEATURES.map((f) => `"${PY_COLUMNS[f]}"`).join(', ')}]
train, test = df.iloc[:${train.length}], df.iloc[${train.length}:]
X_train, y_train = train[features], train["repaid"]
X_test, y_test = test[features], test["repaid"]
`;
	if (!model) return data;
	return `${data}
# The model to explain. min_samples_leaf=10 avoids ties between equally good splits,
# so these trees are exactly the app's.
model = GradientBoostingClassifier(
    n_estimators=${LOAN_MODEL.nStages}, learning_rate=${LOAN_MODEL.learningRate}, max_depth=${LOAN_MODEL.maxDepth},
    min_samples_leaf=${LOAN_MODEL.minSamplesLeaf}, random_state=0
).fit(X_train, y_train)
print(f"test accuracy: {model.score(X_test, y_test):.3f}")
`;
}
