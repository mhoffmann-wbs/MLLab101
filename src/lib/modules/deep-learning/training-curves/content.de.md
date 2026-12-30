<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Netz mit einigen hundert Gewichten kann seine Entscheidungsgrenze fast überallhin biegen. Das ist seine Stärke und
seine Falle: Mit nur 60 Beispielen lernt es zuerst das grobe Muster und danach, wenn du es lässt, die Zufälle dieser
60 Beispiele. Man sieht das, indem man Daten zurückhält. Der **Trainingsverlust** wird auf den Stellen gemessen, aus
denen das Netz lernt; der **Validierungsverlust** auf Stellen, auf denen es nie trainiert. Beide Linien, aufgetragen
über die **Epoche** (ein Durchlauf durch die Trainingsdaten), zeigen dir, wann aus Lernen Auswendiglernen wird.

Das Beispiel ist ein Wattenmeer. Jede Stelle hat eine Position entlang der Küste und landeinwärts und ist bei Flut
entweder überflutet oder trocken. Die wahre Hochwasserlinie schlängelt sich (die gestrichelte Linie auf der Karte),
ist aber nicht scharf: Stellen in ihrer Nähe gehen mal so, mal so aus. Dieses Rauschen kann das Netz nie vorhersagen,
nur auswendig lernen.

Drück im Modus **Du** auf **Trainieren** und beobachte beide Kurven. Der Trainingsverlust sinkt immer weiter. Der
Validierungsverlust sinkt auch, und dann nicht mehr. Drück **Hier stoppen** bei der Epoche, bei der du den Lauf
beenden würdest, und die Anzeige vergleicht deinen Validierungsverlust mit dem, den frühes Stoppen behalten hätte.

<Simulation />

Im Modus **Algorithmus** sieht niemand auf die Kurve. Das übernimmt das **frühe Stoppen** (Early Stopping): Nach jeder
Epoche fragt es, ob der Validierungsverlust besser war als der bisher beste. Wenn ja, werden die Gewichte dieser Epoche
die, die behalten werden. Wenn nein, wächst ein Zähler, und erreicht er die **Geduld** (Patience), endet der Lauf und
die besten Gewichte werden zurückgeholt. Das Raster zeigt dieselbe Regel für alle zwölf Kombinationen aus Lernrate und
Batchgröße.

<TryThis>

- Stoppe im Modus **Du** mit den Standardwerten bei der Epoche, in der du den Validierungsverlust am niedrigsten vermutest. Wie nah liegt dein Stopp an der behaltenen Epoche?
- Trainiere über deine beste Epoche hinaus. Was machen Trainings- und Validierungsverlust, und wie sieht die Karte bei Epoche 300 im Vergleich zu Epoche 60 aus?
- Schalte die Karte bei Epoche 300 auf die Validierungsstellen. Welche Stellen liegen jetzt falsch, die vorher richtig lagen?
- Stelle im Modus **Algorithmus** die Geduld auf 1 und dann auf 50. Welche Einstellung stoppt zu früh, welche zu spät, und was kostet jede?
- Stelle die Lernrate auf 0,01 und die Batchgröße auf 5. Wie viele Epochen verbessert sich der Validierungsverlust, und wo steht er nach 300 Epochen?
- Stelle die Lernrate auf 0,0003 und die Batchgröße auf 60. Greift das frühe Stoppen überhaupt, und warum braucht ein langsamer Lauf eine andere Geduld als ein schneller?
- Sieh dir das Raster an. Warum ändert sich die behaltene Epoche von Zelle zu Zelle so stark, der beste Validierungsverlust aber viel weniger?

</TryThis>

---

## Was die Kurven zeigen

Mit den Standardwerten (Lernrate 0,001, Batchgröße 20) erreicht der Validierungsverlust seinen niedrigsten Wert, 0,445,
in Epoche 60. Frühes Stoppen mit einer Geduld von 20 merkt in Epoche 80, dass ihn 20 Epochen lang nichts unterboten hat,
beendet den Lauf und behält die Gewichte von Epoche 60. Wäre der Lauf bis Epoche 300 weitergegangen, wäre der
Trainingsverlust auf 0,26 gefallen und der Validierungsverlust auf 0,60 gestiegen: Das Netz hätte dann das Rauschen der
60 Trainingsstellen gelernt.

Eine größere Lernrate oder ein kleinerer Batch macht jede Epoche zu einem größeren Schritt, sodass sich die ganze
Geschichte früher abspielt. Bei Lernrate 0,01 und Batchgröße 5 ist die beste Epoche die 3, und der Validierungsverlust
endet bei 3,27, weit über seinem Minimum. Bei Lernrate 0,0003 und Batchgröße 60 fällt der Validierungsverlust in Epoche
300 noch immer, und frühes Stoppen greift nie. Die sinnvolle Zahl der Epochen ist also keine Konstante des Problems,
sondern hängt davon ab, wie schnell du dich hindurchbewegst.

---

## Die Regel

Sei _v_ der Validierungsverlust nach Epoche _e_ und _p_ die Geduld. Frühes Stoppen behält die Epoche mit dem niedrigsten
Validierungsverlust bis zum Stopp und stoppt bei der ersten Epoche, die _p_ Epochen hinter ihr liegt:

<Formula tex={String.raw`e^{*} = \arg\min_{e \le e_{\text{Stopp}}} v_e, \qquad e_{\text{Stopp}} = \min\{\, e : e - e^{*} \ge p \,\}`} />

Das entspricht `EarlyStopping(monitor="val_loss", patience=p, restore_best_weights=True)` in Keras.

Zwei Vorbehalte. Der Validierungsverlust, bei dem du gestoppt hast, ist keine ehrliche Schätzung mehr dafür, wie gut das
Netz auf neuen Daten sein wird, denn du hast die Epoche danach ausgewählt, dass sie darauf gut aussieht; für die
Endnote brauchst du eine dritte Menge. Und mit nur 200 Validierungsstellen ist die Kurve selbst verrauscht, deshalb
reicht eine Geduld von wenigen Epochen selten.

**Fazit:** Der Trainingsverlust sagt dir nur, wie gut das Netz sich erinnert; der Validierungsverlust sagt dir, wie gut
es gelernt hat. Stoppe dort, wo der Validierungsverlust am niedrigsten ist, und lass einen Geduldszähler diese Stelle
finden, damit du nicht zusehen musst.
