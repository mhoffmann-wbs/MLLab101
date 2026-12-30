<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Der Wasserstand eines Sees, jeden Tag gemessen, schwankt nicht um einen Mittelwert. Er **wandert**: Der heutige Pegel
ist der gestrige plus eine kleine Veränderung. **ARIMA** beschreibt eine solche Reihe mit drei Ideen, und die Ordnung
(p, d, q) zählt, wie oft jede davon vorkommt:

- **AR(p)**, Autoregression: Der heutige Wert hängt von den letzten _p_ Werten ab. Hier: Die heutige _Veränderung_
  hängt von den letzten Veränderungen ab.
- **MA(q)**, gleitender Durchschnitt: Der heutige Wert hängt von den letzten _q_ Überraschungen ab, den Fehlern, die das
  Modell an den Tagen davor gemacht hat.
- **I(d)**, Integration: Wandert die Reihe, bildest du zuerst _d_-mal Differenzen und modellierst die Veränderungen
  statt des Pegels.

Die Ordnung liest du aus zwei Diagrammen ab. Die **ACF** zeigt, wie stark die Reihe mit sich selbst _k_ Tage früher
korreliert. Die **PACF** zeigt dasselbe, nachdem herausgerechnet wurde, was die Tage dazwischen schon erklären.

Im **Du**-Modus gehst du in zwei Schritten vor. Wähle zuerst **d**: Das Diagramm zeigt die Reihe nach _d_ Differenzen,
darunter siehst du ACF und PACF. Wähle dann **p** und **q**. Das Modell wird auf den ersten 160 Tagen angepasst und
prognostiziert die letzten 20, die es nie gesehen hat. Die Anzeigetafel vergleicht das **BIC** deines Modells mit dem
besten Modell einer Ordnungssuche. Das BIC bewertet die Anpassung und berechnet für jeden zusätzlichen Term einen
Aufschlag, deshalb ist kleiner besser. Das kleine Diagramm unten rechts zeigt die ACF deiner Residuen: Hat das Modell
die Struktur herausgenommen, sehen sie aus wie Rauschen und bleiben innerhalb des Bandes.

<Simulation />

Wechsle dann zu **Algorithmus**. Er liest keine Diagramme: Er passt für dein d jede Kombination aus p von 0 bis 3 und
q von 0 bis 2 an, Zelle für Zelle, und bewertet jede mit BIC oder AIC. Die beste Zelle wird markiert, das Diagramm zeigt
ihre Prognose. Noch ein Hinweis: Diese App passt mit der _bedingten Methode der kleinsten Quadrate_ an (sie nimmt die
ersten Werte als gegeben), statsmodels dagegen mit _exakter Maximum-Likelihood-Schätzung_. Die Koeffizienten
unterscheiden sich daher leicht; das Python-Snippet zeigt die Zahlen von statsmodels.

---

## Ein Echo von einem Tag: das MA(1)

Im Beispiel **Pakete (MA)** versendet ein Depot etwa 500 Pakete am Tag. Die Zahl wandert nicht, aber eine Überraschung
wirkt einen Tag nach: Kommen die Lkw zu spät, gehen 60 % der liegen gebliebenen Pakete am nächsten Tag raus, und nach
einem Tag mit zusätzlichen frühen Abholungen fehlt am nächsten Tag derselbe Anteil. Jeder Tag ist also die heutige
Überraschung plus −0,6-mal die gestrige, ein MA(1)-Prozess.

Lies ihn mit **d = 0** ab. Die ACF beträgt −0,45 bei Lag 1 und bleibt danach im Band: Sie **bricht** nach Lag 1
**ab**. Die PACF **klingt** dagegen **aus** (−0,45, −0,29, −0,19, dann innerhalb). Das ist das Spiegelbild des Sees und
spricht für ein MA(1). Wer nur auf die PACF schaut, wählt vielleicht ein AR(3): Es braucht drei Koeffizienten, um
nachzuahmen, was ein einziger MA-Term sagt, und das BIC berechnet sie (1522,5 gegenüber 1512,8 für ARIMA(0,0,1)). Das
angepasste θ ist −0,62, derselbe Wert, den statsmodels findet.

Stell **d = 1** ein, und die ACF bei Lag 1 fällt auf −0,63. Ein Wert nahe −0,5 oder darunter ist das Kennzeichen von
**Überdifferenzierung**: Die Reihe kehrte schon zu ihrem Mittelwert zurück, und die Differenz fügt dem MA-Teil einen
Faktor (1 − B) hinzu, den kein invertierbares Modell rückgängig machen kann. statsmodels setzt θ bei ARIMA(0,1,1) auf
−0,999, genau auf den Rand; diese App hält MA-Terme etwas innerhalb davon, bleibt also bei −0,95 stehen, und die Residuen
zeigen bei Lag 1 noch −0,43.

Die Prognose zeigt, wie kurz das Gedächtnis des MA(1) ist: Für Tag 161 addiert sie −0,62-mal die letzte Überraschung
(506,6 Pakete), ab Tag 162 ist sie der Mittelwert, 499,3. Deshalb unterscheidet sich der Test-MAE über 20 Tage kaum
zwischen den Modellen (26,9 gegenüber 27,3 für den Mittelwert allein). Das BIC belohnt die besseren Ein-Tages-Prognosen
auf den Trainingstagen.

<TryThis>

- Sieh dir die ACF bei **d = 0** an. Warum fällt sie selbst nach 20 Lags kaum?
- Stell **d = 1** ein und lies **p** an der PACF ab: Nach welchem Lag bleibt sie innerhalb des Bandes? Setze p auf
  diesen Wert und prüfe die ACF der Residuen.
- Stell **d = 2** ein. Wie groß ist die ACF bei Lag 1 jetzt, und was sagt dir ein so stark negativer Wert über die
  Reihe?
- Lass im **Algorithmus**-Modus die Suche einmal mit **BIC** und einmal mit **AIC** laufen. Wählen beide dasselbe
  Modell? Welches ist größer?
- Vergleiche die angepassten φ mit den wahren Werten in der Tabelle (0,5 und 0,3 bei d = 1). Wie nah kommt der
  Algorithmus heran, und was kommt für einen dritten AR-Term heraus?
- Wechsle zu **Pakete (MA)** mit **d = 0**. Welches Diagramm bricht ab, welches klingt aus? Wähle p und q danach und
  vergleiche dein BIC mit ARIMA(3,0,0), dem Modell, das die PACF allein nahelegt.
- Probier in **Pakete (MA)** ARIMA(0,0,0), den Mittelwert allein. Welcher Stängel der Residuen verrät es?
- Stell **d = 1** ein und passe ARIMA(0,1,1) an. Wo landet θ, und warum liegt der Lag-1-Stängel der Residuen immer noch
  außerhalb des Bandes?

</TryThis>

---

## Differenzen, ARMA und das BIC

Differenzenbildung ersetzt die Reihe durch ihre Veränderungen. Das Ergebnis nach _d_ Differenzen heißt w:

<Formula tex={String.raw`w_t = y_t - y_{t-1} \quad (d = 1), \qquad w_t = (y_t - y_{t-1}) - (y_{t-1} - y_{t-2}) \quad (d = 2)`} />

Das Modell für w ist eine ARMA(p, q)-Gleichung mit einer Konstante c, wobei ε die Überraschungen sind:

<Formula tex={String.raw`w_t = c + \phi_1 w_{t-1} + \dots + \phi_p w_{t-p} + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q}`} />

Das BIC bewertet eine Anpassung durch ihre Likelihood L und berechnet einen Aufschlag für die k angepassten Zahlen,
bei N Beobachtungen:

<Formula tex={String.raw`\text{BIC} = -2 \log L + k \log N`} />

Lesehilfen für w: Bei einem **AR(p)** bricht die PACF nach Lag _p_ ab und die ACF klingt langsam aus; bei einem
**MA(q)** bricht die ACF nach Lag _q_ ab und die PACF klingt langsam aus. BIC und AIC sind nur zwischen Modellen mit
gleichem d und denselben Beobachtungen vergleichbar, weil die Differenzenbildung die Daten verändert, auf denen die
Likelihood berechnet wird.

**Fazit:** ARIMA beschreibt eine Reihe als ihre eigene Vergangenheit plus ihre eigenen vergangenen Fehler, nachdem ein
wandernder Pegel weg differenziert wurde. ACF und PACF grenzen die Ordnungen ein, ein Informationskriterium
entscheidet den Rest, und die Residuen verraten, ob noch etwas übrig ist. Eine Differenz zu viel zeigt sich als stark
negative Autokorrelation bei Lag 1. Bei einer Reihe mit saisonalem Muster
ergänzt saisonales ARIMA dieselben drei Ideen beim Lag der Saison.
