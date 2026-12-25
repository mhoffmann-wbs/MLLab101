/// <reference lib="webworker" />
// Trains the digit CNN for 20 epochs off the main thread. One worker, one run: the page terminates a
// worker to cancel its run. Posts the start (epoch 0) and every epoch with its scores and the net.
import type { DeepNet } from '#lib/ml/deep.ts';
import { EPOCHS, createRun, epochPoint, prepareData, type EpochPoint } from './setup.ts';

export interface TrainRequest {
	/** First-layer kernels (4 × 9) to freeze, or null to learn every layer. */
	kernels: number[][] | null;
	/** The 600 digits, sent once by the page so the data is not bundled a second time. */
	digits: { pixels: number[]; label: number }[];
}
export interface TrainMessage {
	point: EpochPoint;
	net: DeepNet;
}

self.onmessage = (event: MessageEvent<TrainRequest>) => {
	const data = prepareData(event.data.digits);
	const run = createRun(data, event.data.kernels);
	const post = (p: (typeof run.points)[number]) =>
		self.postMessage({ point: epochPoint(data, run, p), net: p.net } satisfies TrainMessage);
	post(run.points[0]);
	while (run.epoch < EPOCHS) post(run.step());
};
