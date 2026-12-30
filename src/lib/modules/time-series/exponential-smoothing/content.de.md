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

---

## Eine Saison, die wächst

Im Beispiel **Wachsendes Muster** expandiert das System in neue Stadtteile (dieselbe Reihe wie im Modul zur Zerlegung).
Die Ausleihen steigen von etwa 15 auf etwa 70 Tausend im Monat, und der Sommerausschlag wächst mit: Jeden Juli liegt
er etwa 42 % über dem Trend, 2017 etwa 8 Tausend, 2024 etwa 29 Tausend. Hier vergleichst du zwei Holt-Winters-Modelle.
Beide beginnen mit denselben Startwerten, die statsmodels aus einem gleitenden Mittel über die ersten fünf Jahre
berechnet.

**Holt-Winters +** führt eine additive Saison: einen Betrag je Kalendermonat, in Tausend. Seine Startwerte setzen den
Juli auf +14 Tausend, den mittleren Ausschlag der frühen Jahre. Die kleinste SSE (1405) findet die Anpassung bei
α = 1, β = 0 und γ = 0: Die Saison bleibt auf ihrer frühen Größe eingefroren, und das Niveau springt zu jedem neuen
Monat, um den Rest auszugleichen. Einen Schritt voraus geht das einigermaßen gut. Zwölf Schritte voraus nicht: Die
Prognose für 2024 setzt beim Niveau des letzten Dezembers an und addiert wieder die kleine Saison, sodass der Juli bei
71 Tausend landet, während 96 Tausend ausgeliehen wurden. Test-MAE: 15,0 Tausend.

**Holt-Winters ×** führt eine multiplikative Saison: einen Faktor je Kalendermonat. Die Prognose ist (Niveau + Trend) ×
Faktor, also gibt derselbe Faktor auf niedrigem Niveau einen kleinen und auf hohem Niveau einen großen Ausschlag. Die
Anpassung wählt mäßige Gewichte (α = 0,14, β = 0,08, γ = 0,11), setzt den Juli auf ×1,47 (+47 %, wahr sind +42 %) und
halbiert die SSE auf 687. Die Prognose für 2024 folgt dem Sommer: Juli 100 gegenüber 96 ausgeliehenen, Test-MAE
4,2 Tausend.

<TryThis>

- Setze bei **SES** α nahe 0 und dann nahe 1. Was macht die angepasste Linie jeweils, und warum kann SES dem Auf und Ab des Jahres nie folgen?
- Wechsle zu **Holt** und lass den Algorithmus anpassen. Er wählt ein großes α und β, und der Test-MAE ist schlechter als bei SES. Warum schneidet ein Trend ohne Saison hier schlecht ab?
- Wechsle zu **Holt-Winters**. Setze α und β klein und finde von Hand ein γ, das SES bei der SSE schlägt. Welchen Wert wählt der Algorithmus?
- Vergleiche den Test-MAE der drei vom Algorithmus angepassten Modelle. Welcher Schritt brachte den größten Gewinn, der Trend oder die Saison?
- Schau dir deine SSE und deinen Test-MAE zusammen an. Kann eine Einstellung die kleinste SSE haben und trotzdem nicht den kleinsten Test-MAE? Probier es mit Holt-Winters aus.
- Erhöhe in **Wachsendes Muster** bei **Holt-Winters +** das γ, damit die Saison wachsen kann. Was passiert mit dem Juli-Wert in der Anzeige, mit der SSE und mit dem Test-MAE? Warum lässt sich der Algorithmus nicht darauf ein?
- Wechsle zu **Holt-Winters ×** und lass die Regler, wo sie starten. Wie schneidet dein Test-MAE gegen die beste additive Anpassung ab?

</TryThis>

---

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

Mit einer multiplikativen Saison teilen die Aktualisierungen durch die Saison, wo die additiven sie abziehen:

<Formula tex={String.raw`\ell_t = \alpha \frac{y_t}{s_{t-m}} + (1-\alpha)(\ell_{t-1} + b_{t-1}), \qquad s_t = \gamma \frac{y_t}{\ell_{t-1} + b_{t-1}} + (1-\gamma)\, s_{t-m}`} />

Die Prognose multipliziert den fortgesetzten Trend mit dem Faktor dieses Monats:

<Formula tex={String.raw`\hat y_{n+h} = (\ell_n + h\, b_n)\, s_{n+h-m\,(\lceil h/m \rceil)}`} />

Die SSE, die der Algorithmus minimiert, ist die Summe der quadrierten Ein-Schritt-Fehler:

<Formula tex={String.raw`\sum_t (y_t - \hat y_t)^2`} />

In **Stetiges Wachstum** starten alle drei Modelle mit einfachen Startwerten, die aus dem ersten oder den ersten
beiden Jahren berechnet werden. In **Wachsendes Muster** starten beide Modelle mit den heuristischen Startwerten von
statsmodels, berechnet aus einem gleitenden Mittel über die ersten fünf Jahre.

**Fazit:** Exponentielle Glättung ist ein gewichtetes Mittel, dessen Gewichte geometrisch abklingen, und jeder
zusätzliche Baustein (Trend, Saison) wird auf dieselbe Weise geglättet. Die besten Gewichte auf den Trainingsdaten
findet eine Suche, aber ein Modell, dem ein Muster der Daten fehlt, rettet auch das beste Gewicht nicht: Hier zählte
die Saison mehr als jeder Wert von α. Und wenn der Ausschlag mit dem Niveau wächst, muss die Saison ein Faktor sein,
kein Betrag.
