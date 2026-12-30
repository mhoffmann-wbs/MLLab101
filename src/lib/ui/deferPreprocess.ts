/**
 * Markup preprocessor for the module pages, used in vite.config.ts (`content.*.md`): wraps each simulation tag that
 * stands on its own line, such as `<Simulation />`, in `<Deferred>` and imports Deferred (see defer.ts).
 */
const LIGHT = new Set(['Formula', 'TryThis', 'MnistCredit']);
export function deferSimulations() {
	return {
		name: 'defer-simulations',
		markup({ content, filename }: { content: string; filename?: string }) {
			if (!filename || !/[/\\]content\.[a-z]+\.md$/.test(filename)) return;
			let wrapped = 0;
			const code = content.replace(
				/^([ \t]*)<([A-Z]\w*)( [^>]*)?\/>[ \t]*$/gm,
				(m, indent, tag) => {
					if (LIGHT.has(tag)) return m;
					wrapped++;
					return `${indent}<Deferred>${m.trim()}</Deferred>`;
				}
			);
			if (!wrapped) return;
			return {
				code: code.replace(
					/<script(\s[^>]*)?>/,
					(s) => `${s}\n\timport Deferred from '#lib/ui/Deferred.svelte';`
				)
			};
		}
	};
}
