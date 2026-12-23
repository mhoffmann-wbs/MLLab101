<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein städtisches Leihradsystem zählt, wie viele Räder die Leute jeden Monat ausleihen. Die Kurve steigt über die Jahre
und schwingt jeden Sommer und Winter auf und ab. Sie besteht also aus drei Dingen zugleich: einem **Trend** (die
langfristige Richtung), einem **Jahresmuster** (ein Verlauf, der sich jedes Jahr wiederholt) und einem **Rest** (was
übrig bleibt). Wenn du den richtigen Trend und das richtige Jahresmuster herausnimmst, sollte der Rest wie Rauschen
aussehen.

Zerlege die Reihe im Modus **Du** selbst. Zieh die beiden Griffe der Trendgeraden (erster und letzter Monat) und dann die
zwölf Punkte des Jahresmusters, einen pro Kalendermonat. Das untere Diagramm zeigt, was dein Modell übrig lässt: die
Reihe minus dein Trend minus dein Jahresmuster. Zwei Zahlen zeigen dir, wie gut du bist: die Streuung des Rests und
seine Autokorrelation bei Lag 12. Ist sie groß, steckt noch ein Jahresmuster im Rest.

<Simulation />

Wechsle dann zu **Algorithmus**. Er führt die **klassische Zerlegung** in vier Schritten aus: Er glättet die Reihe mit
einem zentrierten gleitenden Durchschnitt über ein Jahr (das ist der Trend), zieht ihn ab, mittelt den Rest für jeden
Kalendermonat (das ist das Jahresmuster) und behält den Rest als Residuum. Die Daten sind synthetisch, du kannst also
die wahren Teile einblenden und sehen, wie nah die Methode herankommt.

<TryThis>

- Bring im Modus **Du** den Rest dazu, wie Rauschen auszusehen: keine Balken, die gemeinsam steigen und fallen, und eine Autokorrelation bei Lag 12 innerhalb des Rauschbands. Wie nah kommt dein mittleres quadratisches Residuum an das des Algorithmus?
- Lass dein Jahresmuster gut, mach aber den Trend zu flach (beide Griffe auf gleicher Höhe). Wie sieht der Rest aus, und warum ist er kein Jahresmuster mehr?
- Sieh dir die Gewichte des gleitenden 2×12-Durchschnitts in der Formel unten an. Warum braucht ein Jahresmuster mit 12 Monaten 13 Gewichte, mit ½ an beiden Enden, statt eines einfachen Durchschnitts über 12 Monate?
- Geh im Modus **Algorithmus** durch Schritt 1. Warum hat der Trend in den ersten und letzten 6 Monaten keine Werte?
- Blende die wahren Teile ein. Vergleiche das Jahresmuster des Algorithmus mit dem wahren: Welche Monate liegen daneben, und um wie viel? Warum können sie nicht genau übereinstimmen?

</TryThis>

## Das Modell und seine drei Teile

Das additive Modell sagt, dass die Reihe eine Summe ist:

<Formula tex={String.raw`y_t = T_t + S_t + R_t`} />

Bei Monatsdaten mit Jahresmuster schätzt die klassische Methode den Trend mit einem gleitenden 2×12-Durchschnitt. Er
mittelt 13 benachbarte Monate und zählt die beiden äußeren halb. So ist das Fenster symmetrisch um den Monat t, umfasst
genau ein Jahr und bevorzugt keinen Kalendermonat:

<Formula tex={String.raw`\hat T_t = \frac{1}{12}\left(\tfrac12 y_{t-6} + y_{t-5} + \dots + y_{t+5} + \tfrac12 y_{t+6}\right)`} />

Der Saisonindex eines Kalendermonats ist der mittlere trendbereinigte Wert dieses Monats, so zentriert, dass die zwölf
Werte die Summe null haben:

<Formula tex={String.raw`\hat S_m = \bar d_m - \frac{1}{12}\sum_{j=1}^{12} \bar d_j, \qquad d_t = y_t - \hat T_t`} />

Der Rest ist, was übrig bleibt:

<Formula tex={String.raw`\hat R_t = y_t - \hat T_t - \hat S_t`} />

**Fazit:** Eine Reihe ist Trend plus Jahresmuster plus Rest, und die ersten beiden lassen sich mit einfachen Mittelwerten
schätzen. Wächst das Muster mit dem Niveau, passt eine _multiplikative_ Zerlegung (ein Produkt statt einer Summe)
besser, und Verfahren wie _STL_ kommen mit sich ändernden Mustern und mit den Rändern der Reihe zurecht.
