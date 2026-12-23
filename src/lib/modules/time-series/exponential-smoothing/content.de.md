<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Wie viele Fahrräder werden nächsten Monat ausgeliehen? Eine einfache Antwort ist ein **gewichtetes Mittel der
Vergangenheit**, in dem neuere Monate mehr zählen als ältere. Eine einzige Zahl, das _Glättungsgewicht_ α zwischen 0
und 1, bestimmt, wie schnell die Vergangenheit vergessen wird: Der Monat, der k Schritte zurückliegt, bekommt das
Gewicht α(1−α)<sup>k</sup>. Bei α nahe 1 zählt nur der letzte Monat. Bei α nahe 0 reicht der Durchschnitt weit zurück und
bewegt sich langsam. Das ist die **einfache exponentielle Glättung** (SES).

Zwei Erweiterungen fügen weitere Zustände hinzu, die genauso geglättet werden: **Holt** ergänzt einen _Trend_
(Gewicht β), **Holt-Winters** zusätzlich eine jährliche _Saison_ (Gewicht γ). Die Reihe hier sind acht Jahre monatliche
Fahrradausleihen. Die letzten 12 Monate, also 2024, werden als Testfenster zurückgehalten.

Wähle im Modus **Du** ein Modell und bewege die Regler. Die Linie zeigt, was das Modell für jeden Monat einen Schritt
im Voraus vorhergesagt hat, nur mit den Monaten davor. Die gestrichelte Linie rechts ist die Prognose für 2024, die
Testwerte sind hohle Punkte. Das Scoreboard zeigt die **SSE**, die Summe der quadrierten Ein-Schritt-Fehler auf den
Trainingsmonaten, denn darauf werden die Gewichte angepasst. Darunter steht der Test-MAE (der mittlere Fehler auf 2024).

<Simulation />

Im Modus **Algorithmus** werden die Gewichte durch Minimieren der SSE gefunden. Drück den Knopf und sieh dir die
Suche nach α an: Der Algorithmus probiert alle α von 0 bis 1 durch (β und γ bleiben bei ihren besten Werten), und das
kleine Diagramm zeichnet die SSE nach, während sich die angepasste Linie verändert. Er endet am tiefsten Punkt.

<TryThis>

- Setze bei **SES** α nahe 0 und dann nahe 1. Was macht die angepasste Linie jeweils, und warum kann SES dem Auf und Ab des Jahres nie folgen?
- Wechsle zu **Holt** und lass den Algorithmus anpassen. Er wählt ein großes α und β, und der Test-MAE ist schlechter als bei SES. Warum schneidet ein Trend ohne Saison hier schlecht ab?
- Wechsle zu **Holt-Winters**. Setze α und β klein und finde von Hand ein γ, das SES bei der SSE schlägt. Welchen Wert wählt der Algorithmus?
- Vergleiche den Test-MAE der drei vom Algorithmus angepassten Modelle. Welcher Schritt brachte den größten Gewinn, der Trend oder die Saison?
- Schau dir deine SSE und deinen Test-MAE zusammen an. Kann eine Einstellung die kleinste SSE haben und trotzdem nicht den kleinsten Test-MAE? Probier es mit Holt-Winters aus.

</TryThis>

## Die wichtigsten Formeln

Die einfache exponentielle Glättung führt eine einzige Zahl, das Niveau ℓ, und aktualisiert sie mit jeder neuen
Beobachtung:

<Formula tex={String.raw`\ell_t = \alpha\, y_t + (1-\alpha)\,\ell_{t-1}, \qquad \hat y_{t+1} = \ell_t`} />

Setzt du die Rekursion immer wieder ein, siehst du die Gewichte: Die Beobachtung k Schritte zurück zählt mit

<Formula tex={String.raw`\ell_t = \sum_{k=0}^{\infty} \alpha (1-\alpha)^k\, y_{t-k}`} />

Holt ergänzt einen Trend b, der aus der Änderung des Niveaus geglättet wird:

<Formula tex={String.raw`\ell_t = \alpha\, y_t + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad b_t = \beta(\ell_t - \ell_{t-1}) + (1-\beta)\, b_{t-1}`} />

Holt-Winters (additiv) führt zusätzlich einen Saisonwert für jeden Monat des Jahres, mit Periode m = 12:

<Formula tex={String.raw`\ell_t = \alpha (y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad s_t = \gamma (y_t - \ell_{t-1} - b_{t-1}) + (1-\gamma)\, s_{t-m}`} />

Die Prognose h Monate voraus setzt den Trend fort und wiederholt die Saison dieses Monats:

<Formula tex={String.raw`\hat y_{n+h} = \ell_n + h\, b_n + s_{n+h-m\,(\lceil h/m \rceil)}`} />

Die SSE, die der Algorithmus minimiert, ist die Summe der quadrierten Ein-Schritt-Fehler:

<Formula tex={String.raw`\sum_t (y_t - \hat y_t)^2`} />

Alle drei Modelle starten mit einfachen
Startwerten, die aus dem ersten oder den ersten beiden Jahren berechnet werden.

**Fazit:** Exponentielle Glättung ist ein gewichtetes Mittel, dessen Gewichte geometrisch abklingen, und jeder
zusätzliche Baustein (Trend, Saison) wird auf dieselbe Weise geglättet. Die besten Gewichte auf den Trainingsdaten
findet eine Suche, aber ein Modell, dem ein Muster der Daten fehlt, rettet auch das beste Gewicht nicht: Hier zählte
die Saison mehr als jeder Wert von α.
