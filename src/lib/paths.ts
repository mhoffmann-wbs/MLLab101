import { resolve } from '$app/paths';
import type { Lang } from '#lib/i18n/langs.ts';

// All internal links go through these helpers so the GitHub Pages base path and
// the trailing slash (trailingSlash = 'always') are applied consistently.

export function homeHref(lang: Lang): string {
	return resolve('/[lang=lang]', { lang }) + '/';
}

export function chapterHref(lang: Lang, chapter: string): string {
	return resolve('/[lang=lang]/[chapter]', { lang, chapter }) + '/';
}

export function glossaryHref(lang: Lang): string {
	return resolve('/[lang=lang]/glossary', { lang }) + '/';
}

export function moduleHref(lang: Lang, chapter: string, module: string): string {
	return resolve('/[lang=lang]/[chapter]/[module]', { lang, chapter, module }) + '/';
}

/**
 * The same page in another language, built from the route params. (Slicing the pathname doesn't
 * work: during prerendering resolve() yields relative paths like `../../`.)
 */
export function switchLangHref(params: { chapter?: string; module?: string }, lang: Lang): string {
	if (params.chapter && params.module) return moduleHref(lang, params.chapter, params.module);
	if (params.chapter) return chapterHref(lang, params.chapter);
	return homeHref(lang);
}
