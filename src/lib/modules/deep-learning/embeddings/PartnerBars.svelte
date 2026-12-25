<script lang="ts">
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import type { Point2 } from '#lib/ml/embedding.ts';
	import { NAMES, N, observedShare, predicted } from './setup.ts';

	// For one ingredient: how often each other ingredient was its partner in the recipes (the
	// share of all its pairs), next to what a map predicts: the two things the loss compares.
	let {
		sel,
		observedLabel,
		maps
	}: {
		sel: number;
		observedLabel: string;
		maps: { label: string; color: string; map: readonly Point2[] }[];
	} = $props();

	const lang = $derived(currentLang());
	const names = $derived(NAMES[lang]);
	const observed = $derived(observedShare(sel));
	const rows = $derived(
		Array.from({ length: N }, (_, j) => j)
			.filter((j) => j !== sel)
			.sort((a, b) => observed[b] - observed[a] || a - b)
	);
	const columns = $derived(
		maps.map((m) => ({ ...m, p: predicted(m.map, sel) as readonly number[] }))
	);
	const top = $derived(Math.max(...observed, ...columns.flatMap((c) => c.p)) || 1);
	const pct = (v: number) => fmt(lang, v * 100, 0) + ' %';
</script>

<ul class="bars">
	{#each rows as j (j)}
		<li>
			<span class="name">{names[j]}</span>
			<span class="vals" aria-hidden="true">
				<span
					class="bar"
					style:width="{(observed[j] / top) * 100}%"
					style:background="var(--series-1)"
				></span>
				{#each columns as c (c.label)}
					<span class="bar" style:width="{(c.p[j] / top) * 100}%" style:background={c.color}></span>
				{/each}
			</span>
			<span class="num tabular" aria-hidden="true">
				{[observed[j], ...columns.map((c) => c.p[j])].map(pct).join(' · ')}
			</span>
			<span class="visually-hidden">
				{observedLabel}
				{pct(observed[j])}{#each columns as c (c.label)}, {c.label} {pct(c.p[j])}{/each}
			</span>
		</li>
	{/each}
</ul>

<style>
	.bars {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.3rem;
		font-size: 0.85rem;
	}
	li {
		display: grid;
		grid-template-columns: minmax(5.5rem, 7rem) minmax(0, 1fr) auto;
		gap: 0.5rem;
		align-items: center;
	}
	.vals {
		display: grid;
		gap: 2px;
	}
	.bar {
		display: block;
		height: 5px;
		border-radius: 2px;
		min-width: 1px;
	}
	.num {
		color: var(--ink-2);
		white-space: nowrap;
	}
</style>
