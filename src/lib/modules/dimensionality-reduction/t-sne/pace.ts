import type { TsneRunner } from '#lib/ml/tsne.ts';

/**
 * Iterations per run at most (sklearn `max_iter`), as safety nets: a run ends when sklearn's rules
 * say it has converged, at the limit, or when you pause it. At a low perplexity those rules never fire.
 */
export const MAX_ITER = 100_000;
/** The first iterations (early exaggeration and a little after) run slowly enough to watch and pause. */
const SLOW_UNTIL = 300;
const SLOW_STEPS = 3;
/** After that, each animation frame runs as many iterations as fit in this many milliseconds. */
const FRAME_MS = 12;

/** One animation frame of a run. Returns false once the run is over. */
export function stepFrame(run: TsneRunner): boolean {
	if (run.iter < SLOW_UNTIL) {
		for (let k = 0; k < SLOW_STEPS; k++) if (!run.step()) return false;
		return true;
	}
	const start = performance.now();
	while (performance.now() - start < FRAME_MS) if (!run.step()) return false;
	return true;
}
