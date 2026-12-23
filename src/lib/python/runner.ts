import type { RunRequest, WorkerMessage } from './pyodide.worker.ts';

// One shared worker for the whole site; created on the first "Run" click.
let worker: Worker | null = null;
let nextId = 1;
const listeners = new Map<number, (message: WorkerMessage) => void>();

function getWorker(): Worker {
	if (!worker) {
		worker = new Worker(new URL('./pyodide.worker.ts', import.meta.url), { type: 'module' });
		worker.onmessage = (event: MessageEvent<WorkerMessage>) =>
			listeners.get(event.data.id)?.(event.data);
	}
	return worker;
}

/** Runs code in the shared Pyodide worker; `onMessage` receives status updates and the final result. */
export function runPython(code: string, onMessage: (message: WorkerMessage) => void): void {
	const id = nextId++;
	listeners.set(id, (message) => {
		onMessage(message);
		if (message.type !== 'status') listeners.delete(id);
	});
	getWorker().postMessage({ id, code } satisfies RunRequest);
}
