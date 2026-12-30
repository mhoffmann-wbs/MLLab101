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

---

## Ein Muster, das wächst

Im Beispiel **Wachsendes Muster** expandiert das System in neue Stadtteile. Der Trend steigt von etwa 15 auf etwa 70
Tausend Ausleihen im Monat, und der Sommerausschlag wächst mit: Im Juli 2017 legt er etwa 8 Tausend auf den Trend, im
Juli 2024 etwa 29. Im Verhältnis ist es jedes Jahr derselbe Ausschlag, im Juli etwa 42 % über dem Trend.

Das additive Modell hat einen Wert pro Kalendermonat und kann daher nur einen mittleren Ausschlag anpassen. Der
Algorithmus gibt dem Juli +18 Tausend: zu viel für die frühen Jahre, zu wenig für die späten. Das siehst du in Schritt
2: Die trendbereinigten Juli-Werte streuen von klein bis groß, einer pro Jahr, und der Mittelwert liegt in der Mitte.
Der Rest trägt dann das Jahresmuster selbst, am Anfang auf dem Kopf (die Sommer werden um etwa 7 Tausend zu hoch
geschätzt) und am Ende richtig herum (etwa 7 Tausend zu niedrig), dazwischen fast nichts. Der Rest sieht aus wie eine
Sanduhr, und seine Autokorrelation bei Lag 12 ist 0,40, weit außerhalb des Rauschbands.

Stell das Modell auf **multiplikativ (×)**. Jetzt ist das Jahresmuster ein Faktor: Jeder Kalendermonat liegt um einen
Prozentsatz über oder unter dem Trend, und derselbe Prozentsatz ergibt bei niedrigem Trend einen kleinen Ausschlag und
bei hohem einen großen. Der Algorithmus geht dieselben vier Schritte, teilt aber durch den Trend, statt ihn abzuziehen,
und mittelt die Verhältnisse. Er findet den Juli bei +47 % (wahr sind +42 %) und den Januar bei −40 % (wahr −42 %). Der
Rest schrumpft von 25,3 auf 6,3 (mittleres Quadrat, in Tausend zum Quadrat), etwa die Varianz des Rauschens in diesen
Daten (2,5² = 6,25), und die Sanduhr ist verschwunden.

Woran erkennst du es vorher? Sieh dir die Ausschläge an: Wachsen sie, während die Reihe steigt, ist das Jahresmuster
multiplikativ. Eine verbreitete Alternative ist, zuerst den Logarithmus der Reihe zu nehmen, denn der Logarithmus macht
aus einem Produkt eine Summe, und dann additiv zu zerlegen.

<TryThis>

- Bring im Modus **Du** den Rest dazu, wie Rauschen auszusehen: keine Balken, die gemeinsam steigen und fallen, und eine Autokorrelation bei Lag 12 innerhalb des Rauschbands. Wie nah kommt dein mittleres quadratisches Residuum an das des Algorithmus?
- Lass dein Jahresmuster gut, mach aber den Trend zu flach (beide Griffe auf gleicher Höhe). Wie sieht der Rest aus, und warum ist er kein Jahresmuster mehr?
- Sieh dir die Gewichte des gleitenden 2×12-Durchschnitts in der Formel unten an. Warum braucht ein Jahresmuster mit 12 Monaten 13 Gewichte, mit ½ an beiden Enden, statt eines einfachen Durchschnitts über 12 Monate?
- Geh im Modus **Algorithmus** durch Schritt 1. Warum hat der Trend in den ersten und letzten 6 Monaten keine Werte?
- Blende die wahren Teile ein. Vergleiche das Jahresmuster des Algorithmus mit dem wahren: Welche Monate liegen daneben, und um wie viel? Warum können sie nicht genau übereinstimmen?
- Pass im **Wachsenden Muster** das additive Modell so gut wie möglich von Hand an. Kannst du die Sanduhr zum Verschwinden bringen, indem du den Trend oder die zwölf Punkte verschiebst? Warum nicht?
- Stell auf **multiplikativ (×)** und pass erneut an: erst die Trendgerade, dann die zwölf Prozentwerte. Wie nah kommst du an die 6,3 des Algorithmus?
- Vergleiche im Modus **Algorithmus** Schritt 2 für beide Modelle. Warum streuen die Juli-Punkte im additiven Modell und liegen im multiplikativen beieinander?

</TryThis>

---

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

Das multiplikative Modell ist ein Produkt. Seine Saisonfaktoren haben den Mittelwert 1 (100 % des Trends), und der
Trend ist derselbe gleitende Durchschnitt:

<Formula tex={String.raw`y_t = T_t \cdot S_t \cdot R_t, \qquad \hat S_m = \bar r_m \Big/ \frac{1}{12}\sum_{j=1}^{12} \bar r_j, \qquad r_t = \frac{y_t}{\hat T_t}`} />

**Fazit:** Eine Reihe ist Trend plus Jahresmuster plus Rest, und die ersten beiden lassen sich mit einfachen Mittelwerten
schätzen. Wächst das Muster mit dem Niveau, passt eine multiplikative Zerlegung (ein Produkt statt einer Summe)
besser. Verfahren wie _STL_ kommen mit sich ändernden Mustern und mit den Rändern der Reihe zurecht.
