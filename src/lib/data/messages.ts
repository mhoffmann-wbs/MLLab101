/**
 * A tiny message corpus for naive Bayes. Every message is stored as the vocabulary words it
 * contains (indices into VOCAB, repeats allowed); words outside the vocabulary are ignored.
 * Texts exist in both languages and contain exactly those vocabulary words, so the count
 * matrix is the same in English and German.
 */
export interface Message {
	/** Indices into VOCAB; a repeated index means the word occurs several times. */
	words: number[];
	en: string;
	de: string;
	/** 1 = spam, 0 = not spam. */
	label: 0 | 1;
}

export const VOCAB: { en: string; de: string }[] = [
	{ en: 'free', de: 'gratis' },
	{ en: 'win', de: 'gewinnen' },
	{ en: 'prize', de: 'Preis' },
	{ en: 'now', de: 'jetzt' },
	{ en: 'click', de: 'klicken' },
	{ en: 'offer', de: 'Angebot' },
	{ en: 'meeting', de: 'Treffen' },
	{ en: 'friday', de: 'Freitag' },
	{ en: 'report', de: 'Bericht' },
	{ en: 'lunch', de: 'Mittagessen' },
	{ en: 'team', de: 'Team' },
	{ en: 'thanks', de: 'danke' }
];

/** Class names; index = label. */
export const MESSAGE_CLASSES = [
	{ en: 'not spam', de: 'kein Spam' },
	{ en: 'spam', de: 'Spam' }
];

const m = (label: 0 | 1, words: number[], en: string, de: string): Message => ({
	label,
	words,
	en,
	de
});

export const messagesTrain: Message[] = [
	m(1, [1, 0, 2, 3], 'Win a free prize now!', 'Jetzt gratis einen Preis gewinnen!'),
	m(1, [0, 5, 4, 3], 'Free offer: click now', 'Gratis Angebot: jetzt klicken'),
	m(0, [6, 7], 'Meeting moved to Friday', 'Treffen auf Freitag verschoben'),
	m(1, [4, 1, 2], 'Click to win a prize', 'Klicken und einen Preis gewinnen'),
	m(0, [10, 9, 7], 'Team lunch on Friday', 'Team Mittagessen am Freitag'),
	m(1, [0, 5, 0], 'Free offer, free gift', 'Gratis Angebot, gratis Geschenk'),
	m(0, [8, 11], 'Report is ready, thanks', 'Bericht fertig, danke'),
	m(1, [1, 3, 4], 'Win now, click here', 'Jetzt klicken und gewinnen'),
	m(0, [11, 6], 'Thanks for the meeting', 'Danke für das Treffen'),
	m(1, [2, 5, 3], 'Your prize offer: claim it now', 'Dein Preis, dein Angebot: jetzt sichern'),
	m(0, [8, 6], 'Send the report before the meeting', 'Bericht vor dem Treffen schicken'),
	m(1, [0, 2, 4], 'Free prize, click to claim', 'Gratis Preis: zum Abholen klicken'),
	m(0, [10, 6, 3], 'Team meeting starts now', 'Team Treffen startet jetzt'),
	m(1, [1, 0, 5, 3], 'Win a free offer now', 'Jetzt gewinnen: gratis Angebot'),
	m(0, [9, 10, 11], 'Lunch with the team, thanks', 'Mittagessen mit dem Team, danke'),
	m(1, [4, 3, 0], 'Click now for a free gift', 'Jetzt klicken für ein gratis Geschenk'),
	m(0, [7, 8, 10], 'Friday report for the team', 'Freitag Bericht fürs Team'),
	m(1, [5, 1], 'Limited offer: win big', 'Begrenztes Angebot: gewinnen und sparen'),
	m(0, [0, 7, 9], 'Parking is free, lunch on Friday', 'Parken gratis, Mittagessen am Freitag'),
	m(1, [0, 4], 'Free tickets, click here', 'Gratis Tickets, hier klicken'),
	m(0, [6, 8], 'Meeting notes and report attached', 'Notizen und Bericht zum Treffen'),
	m(1, [11, 1, 2], 'Thanks for joining, win a prize', 'Danke fürs Mitmachen, Preis gewinnen'),
	m(0, [11, 9], 'Thanks, see you at lunch', 'Danke, bis zum Mittagessen'),
	m(1, [0, 9, 5, 3], 'Free lunch offer, now only', 'Gratis Mittagessen: Angebot jetzt'),
	m(0, [10, 5, 11], 'Team offer accepted, thanks', 'Team Angebot angenommen, danke'),
	m(0, [4, 8], 'Please click to open the report', 'Bitte auf den Bericht klicken'),
	m(0, [11, 10, 6, 9], 'Thanks team, meeting at lunch', 'Danke Team, Treffen zum Mittagessen')
];

/** New messages to classify. The last two are tricky on purpose. */
export const messagesTest: Message[] = [
	m(1, [1, 0, 2], 'You can win a free prize', 'Du kannst gratis einen Preis gewinnen'),
	m(0, [10, 6, 7], 'Team meeting on Friday', 'Team Treffen am Freitag'),
	m(0, [0, 9, 10, 3], 'Free lunch for the team now', 'Gratis Mittagessen fürs Team, jetzt'),
	m(1, [5, 4, 1], 'Limited offer: click to win', 'Begrenztes Angebot: klicken und gewinnen'),
	m(0, [1, 10, 9, 7], 'Win a team lunch on Friday', 'Ein Team Mittagessen am Freitag gewinnen'),
	m(
		0,
		[0, 0, 0, 6, 3],
		'Free coffee, free cake, free seats: meeting now',
		'Gratis Kaffee, gratis Kuchen, gratis Plätze: Treffen jetzt'
	)
];

/** Count vector over the vocabulary. */
export function countVector(words: number[]): number[] {
	const v = new Array<number>(VOCAB.length).fill(0);
	for (const w of words) v[w]++;
	return v;
}
