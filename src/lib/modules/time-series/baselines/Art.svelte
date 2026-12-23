<!-- Tile illustration: a seasonal series with a dashed seasonal forecast continuing it; on hover the forecast draws itself, flat first, then seasonal. -->
<script lang="ts">
	import { polyline } from '#lib/ui/art.ts';

	const X0 = 16;
	const XS = 150;
	const XE = 224;
	const wave = (x: number) =>
		62 - 0.08 * (x - X0) - 22 * Math.sin(((x - X0) / 54) * 2 * Math.PI - 1.2);

	const xs = (a: number, b: number, step: number) => {
		const out: number[] = [];
		for (let x = a; x <= b; x += step) out.push(x);
		if (out[out.length - 1] !== b) out.push(b);
		return out;
	};
	const hist = polyline(xs(X0, XS, 3).map((x) => [x, wave(x)]));
	// The forecast repeats the last full season (54 px) of the history
	const seasonal = polyline(xs(XS, XE, 3).map((x) => [x, wave(x - 54)]));
	const flat = polyline([
		[XS, wave(XS)],
		[XE, wave(XS)]
	]);
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<line class="guide" x1={XS} y1="12" x2={XS} y2="100" />
	<path class="line c1" d={hist} />
	<g class="flat">
		<path class="line c2 dashed" d={flat} />
	</g>
	<g class="seasonal">
		<path class="line c2 dashed" d={seasonal} />
	</g>
</svg>

<style>
	.flat {
		opacity: 0;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .flat {
			animation:
				wipe 0.5s ease-out both,
				out 0.3s 0.6s both;
		}
		:global(.tile:is(:hover, :focus-visible)) .seasonal {
			animation: wipe 0.8s 0.7s ease-out both;
		}
	}
	@keyframes wipe {
		from {
			clip-path: inset(0 100% 0 0);
			opacity: 1;
		}
		to {
			clip-path: inset(0 0 0 0);
			opacity: 1;
		}
	}
	@keyframes out {
		from {
			opacity: 1;
		}
		to {
			opacity: 0;
		}
	}
</style>
