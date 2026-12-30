<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Bevor du zu einem klugen Modell greifst, frag dich, was eine einfache Regel schafft. „Nächsten Monat wird es wie diesen
Monat“ oder „nächsten Monat wird es wie im gleichen Monat des Vorjahrs“ brauchen kein Training und sind trotzdem
erstaunlich schwer zu schlagen. Solche **Baselines** sind der Maßstab: Ein Modell, das „wie letztes Jahr“ nicht
schlägt, ist seine Komplexität nicht wert.

Das Diagramm zeigt die monatlichen Fahrradausleihen einer Stadt von 2017 bis 2023. Das letzte Jahr, 2024, ist das
**Testfenster**: Es liegt zeitlich _nach_ den Trainingsdaten, und eine Prognose wird nur an Daten gemessen, die sie nicht
gesehen hat. Zeichne im Modus **Du** deine eigene Prognose für die zwölf Monate von 2024, indem du die Griffe ziehst. Die
Werte von 2024 bleiben verborgen, bis du **2024 aufdecken** drückst. Dann vergleicht die Anzeige deinen **MAE** (den
durchschnittlichen Fehler) mit der besten der vier Regeln unten.

<Simulation />

Wechsle jetzt zu **Algorithmus**. Er spielt die vier Baselines nacheinander ab, jede eine Regel in einem Satz:

- **Naiv** wiederholt den letzten Wert.
- **Mittelwert** sagt den Durchschnitt des gesamten Trainingszeitraums voraus.
- **Drift** zieht eine Gerade vom ersten zum letzten Trainingswert und verlängert sie.
- **Saisonal naiv** wiederholt den gleichen Monat des Vorjahrs.

Die Tabelle bewertet alle vier im Testfenster mit vier Fehlermaßen. MAE und RMSE haben die Einheit der Daten (der RMSE
bestraft große Fehler stärker). Der MAPE ist der Fehler in Prozent des tatsächlichen Werts. Der MASE teilt den MAE
durch den Fehler von „gleicher Monat im Vorjahr“ _auf den Trainingsdaten_ und hat deshalb keine Einheit: Unter 1 heißt
besser als diese Regel im Training, über 1 schlechter. Der beste Wert jeder Spalte ist markiert.

---

## Eine tägliche Reihe: gleicher Tag letzte Woche

Stell das Beispiel auf **Bäckerei, täglich**. Die Bäckerei verkauft jeden Tag Brote, und die Woche prägt die Zahlen:
Montag ist der ruhigste Tag, samstags ist Markttag. Die Saison ist jetzt eine Woche, m = 7, und das Testfenster umfasst
zwei Wochen, also wiederholt die saisonal naive Prognose die letzte Woche zweimal. Naiv kopiert einen Sonntag auf jeden
Tag, und auch Mittelwert und Drift ignorieren die Woche: Alle drei liegen im Schnitt 22 bis 25 Brote pro Tag daneben.
Gleicher Tag letzte Woche liegt 5,7 daneben (MASE 0,73).

Diese Regel ist schwer zu schlagen. Die naheliegende Verbesserung ist, mehrere Wochen Wochentag für Wochentag zu
mitteln, um das Rauschen zu glätten. Hier macht sie es schlechter: Der Durchschnitt der letzten zwei Wochen liegt 8,1
daneben, der der letzten vier 12,0. Das Niveau der Bäckerei wandert (es sank Anfang Oktober und stieg dann um etwa 50
Brote pro Tag), und ein Durchschnitt älterer Wochen hinkt ihm hinterher. Wenn sich das Niveau von Woche zu Woche stärker
bewegt, als die einzelnen Tage um es herum streuen, steckt die meiste Information in der letzten Woche. Das
Python-Snippet gibt den Vier-Wochen-Durchschnitt neben den Baselines aus.

<TryThis>

- Zeichne im Modus **Du** eine Prognose, die den MAE von „saisonal naiv“ schlägt. Was hast du aus der Vergangenheit übernommen, und was hast du dazugegeben?
- Welche Baseline gewinnt, und warum? Achte darauf, wo sich die Reihe wiederholt und was die anderen drei Regeln ignorieren.
- Warum schneidet Drift hier schlecht ab, obwohl die Reihe deutlich steigt? Denk daran, wo die Gerade im Dezember 2023 endet und welchen saisonalen Ausschlag sie nicht kennt.
- Stell dir eine Reihe vor, die manchmal nahe an 0 kommt. Warum würde der MAPE explodieren, und was würdest du stattdessen angeben?
- Zeichne in **Bäckerei, täglich** für jeden Wochentag den Durchschnitt der letzten zwei oder drei Wochen. Schlägt er die letzte Woche? Was müsste bei der Bäckerei anders sein, damit Mitteln hilft?
- Warum schneidet „naiv“ bei der Bäckerei so schlecht ab, obwohl gestern der jüngste Wert ist? Welchen Wochentag kopiert die Regel?
- Warum muss das Testfenster nach den Trainingsdaten liegen? Was wäre falsch daran, zwölf zufällige Monate als Testdaten zu nehmen?

</TryThis>

---

## Die vier Prognosen und die vier Fehler

Mit den Trainingswerten y₁, …, yₙ, dem Prognosehorizont h und der Saisonlänge m (12 Monate bei den Fahrrädern, 7 Tage bei der Bäckerei) lauten die Prognosen
wie unten. Das Aufrunden, ⌈h/m⌉, lässt die saisonal naive Prognose die letzte Saison so oft wiederholen, wie der
Horizont es braucht:

<Formula tex={String.raw`\hat y^{\text{naiv}}_{n+h} = y_n, \qquad \hat y^{\text{Mittel}}_{n+h} = \bar y, \qquad \hat y^{\text{Drift}}_{n+h} = y_n + h\,\frac{y_n - y_1}{n - 1}, \qquad \hat y^{\text{saisonal}}_{n+h} = y_{n+h-m\lceil h/m\rceil}`} />

Mit den Testwerten y und den Prognosen ŷ für T Schritte gilt:

<Formula tex={String.raw`\text{MAE} = \frac1T\sum_t |y_t - \hat y_t|, \qquad \text{RMSE} = \sqrt{\frac1T\sum_t (y_t - \hat y_t)^2}, \qquad \text{MAPE} = \frac1T\sum_t \frac{|y_t - \hat y_t|}{|y_t|}`} />

<Formula tex={String.raw`\text{MASE} = \frac{\text{MAE}}{\frac{1}{n-m}\sum_{t=m+1}^{n} |y_t - y_{t-m}|}`} />

**Fazit:** Die einfachste Regel, die das Muster der Daten respektiert, hier „gleicher Monat im Vorjahr“ oder „gleicher Tag letzte Woche“, legt die Latte.
Bewerte Prognosen immer an einem Fenster, das nach den Trainingsdaten liegt, und gib einen Fehler im Vergleich zu einer
Baseline an, nicht allein.
