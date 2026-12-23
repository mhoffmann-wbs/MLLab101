/// <reference lib="webworker" />
// Runs Python snippets with Pyodide in a Web Worker, so the page stays responsive.
// Pyodide (~10 MB plus packages) is fetched from the CDN on the first run only.

const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v314.0.7/full/';

export interface RunRequest {
	id: number;
	code: string;
}

export type WorkerMessage =
	| { id: number; type: 'status'; status: 'loading' | 'packages' | 'running' }
	| { id: number; type: 'result'; stdout: string; images: string[] }
	| { id: number; type: 'error'; message: string; stdout: string };

interface Pyodide {
	runPythonAsync(code: string): Promise<unknown>;
	loadPackagesFromImports(code: string): Promise<void>;
	setStdout(options: { batched: (text: string) => void }): void;
	setStderr(options: { batched: (text: string) => void }): void;
	globals: { get(name: string): unknown };
}

let pyodide: Promise<Pyodide> | null = null;

// Make matplotlib render off-screen and hand back every open figure as a PNG.
const SETUP = `
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *args, **kwargs: None

def _mllab_figures():
    import base64, io, warnings
    images = []
    for num in plt.get_fignums():
        buffer = io.BytesIO()
        # Agg in Pyodide emits deprecation warnings for fractional sizes – not the reader's problem.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plt.figure(num).savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        images.append(base64.b64encode(buffer.getvalue()).decode())
    plt.close("all")
    return images
`;

async function load(): Promise<Pyodide> {
	const { loadPyodide } = await import(/* @vite-ignore */ `${PYODIDE_URL}pyodide.mjs`);
	const py: Pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
	await py.loadPackagesFromImports('import matplotlib');
	await py.runPythonAsync(SETUP);
	return py;
}

const post = (message: WorkerMessage) => self.postMessage(message);

self.onmessage = async (event: MessageEvent<RunRequest>) => {
	const { id, code } = event.data;
	let stdout = '';
	try {
		if (!pyodide) {
			post({ id, type: 'status', status: 'loading' });
			pyodide = load();
		}
		const py = await pyodide.catch((error) => {
			pyodide = null; // allow a retry after a network failure
			throw error;
		});
		post({ id, type: 'status', status: 'packages' });
		await py.loadPackagesFromImports(code);
		py.setStdout({ batched: (text) => (stdout += text + '\n') });
		py.setStderr({ batched: (text) => (stdout += text + '\n') });
		post({ id, type: 'status', status: 'running' });
		await py.runPythonAsync(code);
		const images = (await py.runPythonAsync('_mllab_figures()')) as { toJs(): string[] };
		post({ id, type: 'result', stdout, images: images.toJs() });
	} catch (error) {
		post({
			id,
			type: 'error',
			message: error instanceof Error ? error.message : String(error),
			stdout
		});
	}
};
