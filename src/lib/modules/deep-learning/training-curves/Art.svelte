<!-- Tile illustration: the training loss keeps falling, the validation loss turns up; a dashed line stops the run at its minimum. -->
<script lang="ts">
	import { ART_H, ART_W, BASE, polyline } from '#lib/ui/art.ts';

	// SVG y grows downward, so a falling loss is a rising y
	const xs = Array.from({ length: 49 }, (_, i) => 24 + i * 4);
	const trainY = (x: number) => 88 - 70 * Math.exp(-(x - 24) / 34);
	const valY = (x: number) => trainY(x) - 7 - 0.0016 * Math.max(0, x - 76) ** 2;
	const curve = (f: (x: number) => number) => polyline(xs.map((x) => [x, f(x)]));
	const stopX = xs.reduce((best, x) => (valY(x) > valY(best) ? x : best));
	const patienceX = Math.min(212, stopX + 44);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<line class="axis" x1="24" x2="216" y1={BASE + 8} y2={BASE + 8} />
	<path class="line c1 draw" d={curve(trainY)} pathLength="1" />
	<path class="line c2 draw" style="--d: 0.3s" d={curve(valY)} pathLength="1" />
	<line class="guide fade" style="--d: 1.1s" x1={stopX} x2={stopX} y1="12" y2={BASE + 8} />
	<line
		class="guide dashed fade"
		style="--d: 1.3s"
		x1={patienceX}
		x2={patienceX}
		y1="12"
		y2={BASE + 8}
	/>
	<circle class="dot pop c2" style="--i: 8" cx={stopX} cy={valY(stopX)} r="4.5" />
</svg>
