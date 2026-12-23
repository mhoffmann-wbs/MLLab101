import { describe, expect, it } from 'vitest';
import { VOCAB, countVector, messagesTest, messagesTrain } from './messages.ts';

const tokens = (s: string) => s.toLowerCase().match(/\p{L}+/gu) ?? [];

describe('messages corpus', () => {
	for (const lang of ['en', 'de'] as const) {
		it(`${lang} texts contain exactly their vocabulary words`, () => {
			const vocab = VOCAB.map((v) => v[lang].toLowerCase());
			for (const msg of [...messagesTrain, ...messagesTest]) {
				const found = new Array(vocab.length).fill(0);
				for (const tok of tokens(msg[lang])) {
					const j = vocab.indexOf(tok);
					if (j >= 0) found[j]++;
				}
				expect(found, msg[lang]).toEqual(countVector(msg.words));
			}
		});
	}
});
