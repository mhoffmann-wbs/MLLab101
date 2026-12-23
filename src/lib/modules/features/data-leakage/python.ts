import type { Loan, LoanFeature } from '#lib/data/features.ts';

export interface Params {
	past: Loan[];
	next: Loan[];
	cols: LoanFeature[];
}

const NAMES = ['pages', 'prevLate', 'examSeason', 'memberYears', 'reminders', 'late'] as const;

const rows = (loans: Loan[], names: readonly string[]) => {
	const lines: string[] = [];
	for (let i = 0; i < loans.length; i += 3)
		lines.push(
			'    ' +
				loans
					.slice(i, i + 3)
					.map((l) => `[${names.map((n) => l[n as keyof Loan]).join(', ')}]`)
					.join(', ') +
				','
		);
	return lines.join('\n');
};

export const python = ({ past, next, cols }: Params) => {
	const head = `import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

# 120 past loans, all ended: every column is filled in, including the reminders
past = pd.DataFrame([
${rows(past, NAMES)}
], columns=${JSON.stringify([...NAMES])})

# Next month's 60 loans, as they look at checkout: no reminder letter has been sent yet
new = pd.DataFrame([
${rows(
	next,
	NAMES.filter((n) => n !== 'reminders')
)}
], columns=${JSON.stringify(NAMES.filter((n) => n !== 'reminders'))})
new["reminders"] = 0

print(f"late share: past {past.late.mean():.3f}, next month {new.late.mean():.3f}")
print(f"always 'on time': past {1 - past.late.mean():.3f}, next month {1 - new.late.mean():.3f}")
`;
	if (!cols.length)
		return `${head}
# No columns chosen: the model can only predict the majority class
print("Choose at least one column to fit a model.")
`;
	return `${head}
cols = ${JSON.stringify(cols)}  # the columns the model may use
model = LogisticRegression(max_iter=10000)  # C = 1, columns not scaled

# 1. What the past says: 5-fold cross-validation on the past loans
cv = cross_val_score(model, past[cols], past["late"], cv=StratifiedKFold(5))
print(f"CV accuracy on past loans: {cv.mean():.3f}")

# 2. What happens live: fit on all past loans, predict next month at checkout
model.fit(past[cols], past["late"])
print(f"live accuracy next month:  {model.score(new[cols], new['late']):.3f}")
print({c: round(float(w), 3) for c, w in zip(cols, model.coef_[0])}, "intercept", round(float(model.intercept_[0]), 3))
`;
};
