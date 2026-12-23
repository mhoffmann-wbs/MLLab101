import { stratifiedKFold } from '#lib/ml/evaluation.ts';
import { fitLogistic, predictLabel, type LogisticModel } from '#lib/ml/logistic.ts';
import { accuracy } from '#lib/ml/metrics.ts';
import { LOAN_FEATURES, type Loan, type LoanFeature } from '#lib/data/features.ts';

/** A logistic model on some columns; with no columns it predicts the majority class. */
export interface ColumnModel {
	cols: LoanFeature[];
	model: LogisticModel | null;
	majority: 0 | 1;
}

const rowOf = (l: Loan, cols: readonly LoanFeature[]) => cols.map((c) => l[c]);

export function fitColumns(loans: Loan[], cols: readonly LoanFeature[]): ColumnModel {
	const y = loans.map((l) => l.late);
	const late = y.reduce<number>((s, v) => s + v, 0);
	const majority = late * 2 > y.length ? 1 : 0;
	const model = cols.length
		? fitLogistic(
				loans.map((l) => rowOf(l, cols)),
				y,
				{ C: 1 }
			)
		: null;
	return { cols: [...cols], model, majority };
}

export const predictLoan = (m: ColumnModel, l: Loan): number =>
	m.model ? predictLabel(m.model, rowOf(l, m.cols)) : m.majority;

/** 5-fold stratified cross-validated accuracy of the model on these columns. */
export function cvAccuracy(loans: Loan[], cols: readonly LoanFeature[], k = 5): number {
	const y = loans.map((l) => l.late);
	let hits = 0;
	for (const sp of stratifiedKFold(y, k)) {
		const m = fitColumns(
			sp.train.map((i) => loans[i]),
			cols
		);
		for (const i of sp.test) if (predictLoan(m, loans[i]) === y[i]) hits++;
	}
	return hits / loans.length;
}

export const liveAccuracy = (m: ColumnModel, loans: Loan[]) =>
	accuracy(
		loans.map((l) => l.late),
		loans.map((l) => predictLoan(m, l))
	);

export interface SelectionStep {
	/** Columns chosen so far. */
	selected: LoanFeature[];
	/** CV accuracy with these columns. */
	cv: number;
	/** CV accuracy of adding each remaining column to `selected`. */
	candidates: { col: LoanFeature; cv: number }[];
	/** The column added next, or null when nothing improves and the search stops. */
	next: LoanFeature | null;
}

/** Greedy forward selection by CV accuracy: add the best column, stop when nothing improves. */
export function forwardSelect(loans: Loan[]): SelectionStep[] {
	const steps: SelectionStep[] = [];
	let selected: LoanFeature[] = [];
	let cv = cvAccuracy(loans, selected);
	for (;;) {
		const candidates = LOAN_FEATURES.filter((c) => !selected.includes(c)).map((col) => ({
			col,
			cv: cvAccuracy(loans, [...selected, col])
		}));
		let best: { col: LoanFeature; cv: number } | null = null;
		for (const c of candidates) if (!best || c.cv > best.cv) best = c;
		const improves = best !== null && best.cv > cv + 1e-12;
		steps.push({ selected, cv, candidates, next: improves ? best!.col : null });
		if (!improves || !best) return steps;
		selected = [...selected, best.col];
		cv = best.cv;
	}
}
