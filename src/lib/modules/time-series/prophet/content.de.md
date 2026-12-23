<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Zoo will wissen, wie viele Besucher im nächsten Quartal kommen. Die Tageszahlen zeigen ein Wachstum, das mal
schneller und mal langsamer wird, einen großen Sommerberg, volle Wochenenden und ruhige Tage um Neujahr und
Heiligabend. **Prophet**, die Prognosebibliothek, behandelt so eine Reihe als Regression mit selbstgebauten Spalten: ein
biegsamer **Trend**, glatte **Jahres-** und **Wochenwellen** aus Sinus und Kosinus und eine Delle je **Feiertag**. Die
Teile werden einfach addiert.

Im Modus **Du** baust du dieses Modell Teil für Teil. Zuerst biegst du den Trend: Zieh die Knoten der Linie und setze
_Changepoints_ dorthin, wo sich das Wachstum ändert. Dann fügst du Jahres-Terme hinzu, Welle für Welle, jede mit einer
Amplitude (wie hoch) und einer Phase (wo der Gipfel liegt). Ein einzelner Wochen-Term ergibt eine glatte Welle; für den
Sprung am Wochenende brauchst du mehrere. Zum Schluss stellst du die Größe der beiden Feiertagsdellen ein. Die kleinen
Felder darunter zeigen jeden Teil für sich, und der **MSE** über alle 1096 Tage verrät, wie gut die Summe passt.

<Simulation />

Wechsle zu **Algorithmus**: Er passt alle Spalten auf einmal mit kleinsten Quadraten an, und zwar mit _deinen_
Changepoint-Tagen. Das Modell erscheint in vier Schritten: erst nur der Trend, dann mit der Jahressaison, dann mit der
Wochensaison, dann mit den Feiertagen. Im letzten Schritt schaut das Modell außerdem 90 Tage über die Daten hinaus.

<TryThis>

- Setze einen Changepoint dorthin, wo sich das Wachstum sichtbar ändert. Sinkt der MSE deiner Linie? Vergleiche ihn mit
  dem Wert des Algorithmus für dieselben Changepoint-Tage.
- Füge Jahres-Terme nacheinander hinzu. Wie viele brauchst du, bis der Sommerberg stimmt?
- Vergleiche einen Wochen-Term mit dreien. Warum braucht der Wochenend-Sprung mehrere Terme, während eine einzelne Welle
  ihn nicht hinbekommt?
- Setze einen Changepoint an eine falsche Stelle, zum Beispiel in die ersten Monate. Was macht der Algorithmus damit?
- Geh im Modus **Algorithmus** bis zum letzten Schritt und sieh dir die Prognose an. Warum behält sie die letzte
  Steigung des Trends, und was müsstest du wissen, um ihr zu trauen?

</TryThis>

## Das Modell

Das Modell addiert drei Teile und etwas Rauschen:

<Formula tex={String.raw`y(t) = g(t) + s(t) + h(t) + \varepsilon_t`} />

Der Trend _g_ ist stückweise linear. Er beginnt mit einer Steigung _k_ und ändert sie an
jedem Changepoint _c<sub>j</sub>_ um δ<sub>j</sub>. Mit _t_ in Jahren:

<Formula tex={String.raw`g(t) = m + k\,t + \sum_{j} \delta_j \,\max(0,\, t - c_j)`} />

Die Saison ist eine Fourier-Reihe mit der Periode _P_ (365,25 Tage für das Jahr, 7 für die Woche). Jeder weitere Term
fügt eine schnellere Welle hinzu:

<Formula tex={String.raw`s(t) = \sum_{k=1}^{K} a_k \sin\!\left(\frac{2\pi k t}{P}\right) + b_k \cos\!\left(\frac{2\pi k t}{P}\right)`} />

Ein Sinus und ein Kosinus derselben Frequenz ergeben zusammen eine Welle mit Amplitude und Phase:
_a_ sin _x_ + _b_ cos _x_ = _A_ sin(_x_ + φ) mit _A_ = √(_a_² + _b_²). Genau das stellen deine Regler ein. Feiertage sind
Indikatorspalten:

<Formula tex={String.raw`h(t) = \sum_i \beta_i \,\mathbf{1}[t \text{ ist Feiertag } i]`} />

Das alles sind einfach Spalten, die Anpassung ist also gewöhnliche lineare Regression.

**Fazit:** Ein Prognosemodell kann eine schlichte Regression auf gut gewählten Spalten für Trend, Saisons und Feiertage
sein. Das echte Prophet legt Priors auf die Steigungsänderungen und die Fourier-Koeffizienten, was wie eine Ridge- oder
Lasso-Strafe wirkt, und setzt selbst viele mögliche Changepoints, von denen die Strafe die meisten abschaltet. Hier hast
du ein paar von Hand gewählt und einfache kleinste Quadrate benutzt, deshalb kann ein falsch gesetzter Changepoint
schaden.
