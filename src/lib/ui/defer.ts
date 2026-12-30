/**
 * Step-by-step mounting of the simulations on a module page.
 *
 * Svelte mounts a page in one synchronous pass, so after a client-side navigation the browser
 * shows nothing until every simulation has computed its fits. `Deferred` (wrapped around each
 * simulation by `deferSimulations` in deferPreprocess.ts) lets the text appear first and mounts the
 * simulations one per frame, top to bottom.
 *
 * The first page load is not deferred: it is prerendered and hydrated, and hydration must see
 * the same markup the server rendered.
 */

let hydrated = false;
const queue: (() => void)[] = [];
let running = false;

/** Called once the first page has hydrated (root layout's onMount). */
export function markHydrated() {
	hydrated = true;
}

/** True when a newly created `Deferred` should wait for its turn. */
export function shouldDefer() {
	return hydrated;
}

/** Runs `fn` after the next paint, after every task queued before it. */
export function enqueue(fn: () => void) {
	queue.push(fn);
	if (!running) {
		running = true;
		next();
	}
}

function next() {
	// requestAnimationFrame runs just before a paint; the timeout runs after it.
	requestAnimationFrame(() =>
		setTimeout(() => {
			queue.shift()?.();
			if (queue.length) next();
			else running = false;
		}, 0)
	);
}
