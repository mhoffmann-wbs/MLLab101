<script lang="ts">
	import hljs from 'highlight.js/lib/core';
	import python from 'highlight.js/lib/languages/python';
	import { currentLang, t } from '#lib/i18n/index.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import { FRAMEWORKS, type Framework, type FrameworkCode } from './frameworks.ts';
	import { runPython } from './runner.ts';

	hljs.registerLanguage('python', python);

	/**
	 * `label` names the code region; give each panel its own when a page has several. `code` is one
	 * scikit-learn snippet, or one snippet per framework (deep-learning modules): then tabs switch
	 * between them, and only the NumPy tab can run in the browser.
	 */
	let { code: source, label = 'Python code' }: { code: string | FrameworkCode; label?: string } =
		$props();
	const lang = $derived(currentLang());
	let framework = $state<Framework>('numpy');
	const multi = $derived(typeof source !== 'string');
	const code = $derived(typeof source === 'string' ? source : source[framework]);
	const install = $derived(
		multi ? FRAMEWORKS.find((f) => f.value === framework)?.install : undefined
	);
	const html = $derived(hljs.highlight(code, { language: 'python' }).value);
	let copied = $state(false);

	type RunState =
		| { kind: 'idle' }
		| { kind: 'busy'; status: 'loading' | 'packages' | 'running' }
		| { kind: 'done'; stdout: string; images: string[] }
		| { kind: 'error'; message: string; stdout: string };
	let run = $state<RunState>({ kind: 'idle' });
	const busy = $derived(run.kind === 'busy');

	// Seconds since the run started, so a long first download doesn't look frozen.
	let elapsed = $state(0);
	$effect(() => {
		if (!busy) return;
		elapsed = 0;
		const timer = setInterval(() => elapsed++, 1000);
		return () => clearInterval(timer);
	});

	function execute() {
		run = { kind: 'busy', status: 'running' };
		runPython(code, (message) => {
			if (message.type === 'status') run = { kind: 'busy', status: message.status };
			else if (message.type === 'result')
				run = { kind: 'done', stdout: message.stdout, images: message.images };
			else run = { kind: 'error', message: message.message, stdout: message.stdout };
		});
	}

	async function copy() {
		await navigator.clipboard.writeText(code);
		copied = true;
		setTimeout(() => (copied = false), 1500);
	}
</script>

<details class="python">
	<summary>
		<span class="badge">py</span>
		{t(lang, 'python.show')}
	</summary>
	<div class="body">
		{#if multi}
			<div class="frameworks">
				<SegmentedControl
					options={FRAMEWORKS.map(({ value, label }) => ({ value, label }))}
					bind:value={framework}
					label={t(lang, 'python.framework')}
				/>
			</div>
		{/if}
		<div class="bar">
			<small>
				{#if install}
					{t(lang, 'python.local')} <code>{install}</code>
				{:else}
					{t(lang, 'python.note')}
				{/if}
			</small>
			<div class="actions">
				<button type="button" onclick={copy}
					>{copied ? t(lang, 'python.copied') : t(lang, 'python.copy')}</button
				>
				{#if !install}
					<button type="button" class="run" onclick={execute} disabled={busy}>
						▶ {run.kind === 'idle' ? t(lang, 'python.run') : t(lang, 'python.runAgain')}
					</button>
				{/if}
			</div>
		</div>
		<!-- Scrollable code must be keyboard-reachable (WCAG 2.1.1), hence the tabindex. -->
		<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
		<!-- eslint-disable-next-line svelte/no-at-html-tags -->
		<pre tabindex="0" role="region" aria-label={label}><code class="hljs">{@html html}</code></pre>
		{#if run.kind !== 'idle' && !install}
			<div class="output" aria-live="polite">
				<h4>{t(lang, 'python.output')}</h4>
				{#if run.kind === 'busy'}
					<p class="status">
						<span class="spinner" aria-hidden="true"></span>{t(lang, `python.${run.status}`)}
						{#if elapsed > 2}<span class="elapsed">{elapsed} s</span>{/if}
					</p>
				{:else}
					{#if run.kind === 'error'}
						<p class="error">⚠ {t(lang, 'python.error')}</p>
					{/if}
					{#if run.stdout.trim()}
						<!-- Scrollable code must be keyboard-reachable (WCAG 2.1.1), hence the tabindex. -->
						<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
						<pre
							class="stdout"
							tabindex="0"
							role="region"
							aria-label={t(lang, 'python.output')}>{run.stdout.trimEnd()}</pre>
					{:else if run.kind === 'done' && !run.images.length}
						<p class="status">{t(lang, 'python.noOutput')}</p>
					{/if}
					{#if run.kind === 'error'}
						<!-- Scrollable code must be keyboard-reachable (WCAG 2.1.1), hence the tabindex. -->
						<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
						<pre
							class="stdout error-text"
							tabindex="0"
							role="region"
							aria-label={t(lang, 'python.error')}>{run.message
								.trim()
								.split('\n')
								.slice(-6)
								.join('\n')}</pre>
					{:else}
						{#each run.images as src, i (i)}
							<img src="data:image/png;base64,{src}" alt="Matplotlib figure {i + 1}" />
						{/each}
					{/if}
				{/if}
			</div>
		{/if}
	</div>
</details>

<style>
	.python {
		border: 1px solid var(--border);
		border-radius: var(--radius);
		background: var(--surface);
		margin: 1rem 0;
	}
	summary {
		cursor: pointer;
		padding: 0.6rem 1rem;
		font-weight: 600;
		display: flex;
		align-items: center;
		gap: 0.6rem;
	}
	.badge {
		font-family: var(--mono);
		font-size: 0.75rem;
		background: var(--series-4);
		color: #0b0b0b;
		border-radius: 4px;
		padding: 0 0.35rem;
	}
	.body {
		border-top: 1px solid var(--border);
	}
	.bar {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 1rem;
		padding: 0.4rem 1rem;
		color: var(--muted);
	}
	.frameworks {
		padding: 0.6rem 1rem 0;
	}
	.bar code {
		font-family: var(--mono);
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.actions {
		display: flex;
		gap: 0.4rem;
	}
	.bar button.run {
		background: var(--accent-fill);
		border-color: var(--accent-fill);
		color: var(--accent-ink);
		font-weight: 600;
	}
	.bar button:disabled {
		opacity: 0.6;
		cursor: default;
	}
	.output {
		border-top: 1px solid var(--border);
		padding: 0.75rem 1rem 1rem;
	}
	.output h4 {
		margin: 0 0 0.4rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.stdout {
		margin: 0 0 0.75rem;
		padding: 0.6rem 0.8rem;
		background: var(--surface-2);
		border-radius: 6px;
		font-size: 0.82rem;
		white-space: pre-wrap;
	}
	.error,
	.error-text {
		color: var(--critical);
	}
	.error {
		font-weight: 600;
		margin: 0 0 0.4rem;
	}
	.status {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		color: var(--ink-2);
		margin: 0;
	}
	.elapsed {
		font-variant-numeric: tabular-nums;
		color: var(--muted);
	}
	.spinner {
		width: 14px;
		height: 14px;
		border: 2px solid var(--border);
		border-top-color: var(--accent);
		border-radius: 50%;
		animation: spin 0.8s linear infinite;
	}
	@keyframes spin {
		to {
			transform: rotate(360deg);
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.spinner {
			animation: none;
		}
	}
	img {
		display: block;
		max-width: 100%;
		margin: 0.5rem 0;
		border-radius: 6px;
		background: #fff;
	}
	.bar button {
		border: 1px solid var(--border);
		background: var(--surface-2);
		color: var(--ink);
		border-radius: 6px;
		padding: 0.15rem 0.6rem;
		cursor: pointer;
		font-size: 0.85rem;
	}
	pre {
		margin: 0;
		padding: 0.75rem 1rem 1rem;
		overflow-x: auto;
		font-size: 0.85rem;
		line-height: 1.5;
	}
	/* Syntax colours from the chart palette so both themes stay readable. */
	pre :global(.hljs-keyword),
	pre :global(.hljs-built_in) {
		color: var(--code-keyword);
	}
	pre :global(.hljs-string) {
		color: var(--code-string);
	}
	pre :global(.hljs-number),
	pre :global(.hljs-literal) {
		color: var(--code-number);
	}
	pre :global(.hljs-comment) {
		color: var(--muted);
		font-style: italic;
	}
	pre :global(.hljs-title),
	pre :global(.hljs-params) {
		color: var(--code-title);
	}
</style>
