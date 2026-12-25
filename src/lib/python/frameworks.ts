/**
 * Deep-learning modules ship one snippet per framework. Only NumPy runs in the browser (Pyodide); the
 * PyTorch and Keras versions build the same model and are meant to be copied and run locally.
 */
export type Framework = 'numpy' | 'pytorch' | 'keras';

export type FrameworkCode = Record<Framework, string>;

export const FRAMEWORKS: { value: Framework; label: string; install?: string }[] = [
	{ value: 'numpy', label: 'NumPy' },
	{ value: 'pytorch', label: 'PyTorch', install: 'pip install torch' },
	{ value: 'keras', label: 'Keras', install: 'pip install tensorflow' }
];
