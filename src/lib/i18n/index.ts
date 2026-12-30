import { page } from '$app/state';
import en from './en';
import de from './de';

import { isLang, type Lang } from './langs';

export * from './langs';

const dictionaries = { en, de };
export type MessageKey = keyof typeof en;

/** Look up a UI string; `{name}` placeholders are filled from `vars`. */
export function t(lang: Lang, key: MessageKey, vars: Record<string, string | number> = {}): string {
	return dictionaries[lang][key].replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
}

/** Current language from the route; usable in components below `[lang=lang]`. */
export function currentLang(): Lang {
	const l = page.params.lang;
	return l && isLang(l) ? l : 'en';
}

/** Locale-aware number formatting (decimal comma in German) with a typographic minus sign. */
export function fmt(lang: Lang, value: number, digits = 2): string {
	return formatter(lang, digits).format(value).replace('-', '−');
}

// toLocaleString(locale, options) builds a new Intl.NumberFormat on every call, which is slow on
// pages that format thousands of numbers; one cached formatter per language and digit count.
const formatters = new Map<string, Intl.NumberFormat>();
function formatter(lang: Lang, digits: number): Intl.NumberFormat {
	const key = `${lang}|${digits}`;
	let f = formatters.get(key);
	if (!f) {
		f = new Intl.NumberFormat(lang === 'de' ? 'de-DE' : 'en-US', {
			minimumFractionDigits: digits,
			maximumFractionDigits: digits
		});
		formatters.set(key, f);
	}
	return f;
}
