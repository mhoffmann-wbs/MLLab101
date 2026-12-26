/// <reference lib="webworker" />
// Trains "your" network off the main thread, one epoch per request, so the page can pause between epochs.
// The augmented set (2400 digits) takes about 125 ms per epoch, too long for an animation frame.
import { createTrainer, mlpAccuracy, mlpLoss, type Mlp, type Trainer } from '#lib/ml/nn.ts';

export type TrainRequest =
	| {
			type: 'init';
			start: Mlp;
			X: number[][];
			Y: number[][];
			y: number[];
			/** The test sets to score after every epoch (as scanned, shifted). */
			tests: { X: number[][]; y: number[] }[];
			opts: { optimizer: 'adam' | 'sgd'; learningRate: number; batchSize: number; alpha: number };
	  }
	| { type: 'step' };

export interface TrainMessage {
	epoch: number;
	net: Mlp;
	loss: number;
	tr: number;
	te: number[];
}

let trainer: Trainer | null = null;
let init: Extract<TrainRequest, { type: 'init' }> | null = null;

const score = (net: Mlp, epoch: number): TrainMessage => ({
	epoch,
	net,
	loss: mlpLoss(net, init!.X, init!.Y),
	tr: mlpAccuracy(net, init!.X, init!.y),
	te: init!.tests.map((s) => mlpAccuracy(net, s.X, s.y))
});

self.onmessage = (event: MessageEvent<TrainRequest>) => {
	const msg = event.data;
	if (msg.type === 'init') {
		init = msg;
		trainer = createTrainer(msg.start, msg.X, msg.Y, {
			optimizer: { kind: msg.opts.optimizer, learningRate: msg.opts.learningRate },
			batchSize: msg.opts.batchSize,
			alpha: msg.opts.alpha
		});
		return;
	}
	if (!trainer) return;
	const net = trainer.step();
	self.postMessage(score(net, trainer.epoch) satisfies TrainMessage);
};
