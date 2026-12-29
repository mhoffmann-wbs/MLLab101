<!--
	Ordinal encoding section: the example switch (districts / energy class) and the mode switch,
	passed as a header snippet to the component of the chosen example.
-->
<script lang="ts">
	import { currentLang, t } from '#lib/i18n/index.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import OrdinalDistricts from './OrdinalDistricts.svelte';
	import OrdinalEnergy from './OrdinalEnergy.svelte';

	const text = {
		en: {
			districts: 'Districts',
			energy: 'Energy class',
			scenarioDistricts:
				'40 flats in four districts. The names have no natural order, so any order is a guess.',
			scenarioEnergy:
				'76 flats with an energy class from A (best) to G. Here the labels give the order. A and G are rare: one training flat each. Filled dots are the 40 training flats; your order is scored on the 36 hollow test flats.'
		},
		de: {
			districts: 'Stadtteile',
			energy: 'Energieklasse',
			scenarioDistricts:
				'40 Wohnungen in vier Stadtteilen. Die Namen haben keine natürliche Reihenfolge, jede Reihenfolge ist also geraten.',
			scenarioEnergy:
				'76 Wohnungen mit einer Energieklasse von A (beste) bis G. Hier geben die Namen die Reihenfolge vor. A und G sind selten: je eine Trainingswohnung. Gefüllte Punkte sind die 40 Trainingswohnungen; deine Reihenfolge wird auf den 36 hohlen Testwohnungen bewertet.'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);

	let example = $state<'districts' | 'energy'>('districts');
	let mode = $state<'manual' | 'model'>('manual');

	const exampleOptions = $derived([
		{ value: 'districts' as const, label: L.districts },
		{ value: 'energy' as const, label: L.energy }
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
		<p class="scenario">
			{example === 'energy' ? L.scenarioEnergy : L.scenarioDistricts}
		</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
{/snippet}

{#if example === 'energy'}
	<OrdinalEnergy {mode} {header} />
{:else}
	<OrdinalDistricts {mode} {header} />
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
