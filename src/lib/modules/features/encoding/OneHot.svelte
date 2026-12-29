<!--
	One-hot encoding section: the example switch (districts / rare and new districts) and the mode switch,
	passed as a header snippet to the component of the chosen example.
-->
<script lang="ts">
	import { currentLang, t } from '#lib/i18n/index.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import OneHotDistricts from './OneHotDistricts.svelte';
	import OneHotRare from './OneHotRare.svelte';

	const text = {
		en: {
			districts: 'Districts',
			rare: 'Rare & new districts',
			scenarioDistricts:
				'40 flats in four districts with no natural order. The score is the RMSE on these flats.',
			scenarioRare:
				'Eight districts. Three of them are rare in the training set (one or two flats), and Newfield appears only among the test flats. Scored on the 29 test flats.'
		},
		de: {
			districts: 'Stadtteile',
			rare: 'Seltene & neue Stadtteile',
			scenarioDistricts:
				'40 Wohnungen in vier Stadtteilen ohne natürliche Reihenfolge. Bewertet wird der RMSE auf diesen Wohnungen.',
			scenarioRare:
				'Acht Stadtteile. Drei davon sind im Trainingsset selten (ein oder zwei Wohnungen), und Neufeld kommt nur unter den Testwohnungen vor. Bewertet auf den 29 Testwohnungen.'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);

	let example = $state<'districts' | 'rare'>('districts');
	let mode = $state<'manual' | 'model'>('manual');

	const exampleOptions = $derived([
		{ value: 'districts' as const, label: L.districts },
		{ value: 'rare' as const, label: L.rare }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
</script>

{#snippet header()}
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={example}
			/>
		</div>
		<p class="note scenario">
			{example === 'rare' ? L.scenarioRare : L.scenarioDistricts}
		</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
{/snippet}

{#if example === 'rare'}
	<OneHotRare {mode} {header} />
{:else}
	<OneHotDistricts {mode} {header} />
{/if}

<style>
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
</style>
