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

<TryThis>

- Zeichne im Modus **Du** eine Prognose, die den MAE von „saisonal naiv“ schlägt. Was hast du aus der Vergangenheit übernommen, und was hast du dazugegeben?
- Welche Baseline gewinnt, und warum? Achte darauf, wo sich die Reihe wiederholt und was die anderen drei Regeln ignorieren.
- Warum schneidet Drift hier schlecht ab, obwohl die Reihe deutlich steigt? Denk daran, wo die Gerade im Dezember 2023 endet und welchen saisonalen Ausschlag sie nicht kennt.
- Stell dir eine Reihe vor, die manchmal nahe an 0 kommt. Warum würde der MAPE explodieren, und was würdest du stattdessen angeben?
- Warum muss das Testfenster nach den Trainingsdaten liegen? Was wäre falsch daran, zwölf zufällige Monate als Testdaten zu nehmen?

</TryThis>

## Die vier Prognosen und die vier Fehler

Mit den Trainingswerten y₁, …, yₙ, dem Prognosehorizont h und der Saisonlänge m (hier 12 Monate) lauten die Prognosen:

<Formula tex={String.raw`\hat y^{\text{naiv}}_{n+h} = y_n, \qquad \hat y^{\text{Mittel}}_{n+h} = \bar y, \qquad \hat y^{\text{Drift}}_{n+h} = y_n + h\,\frac{y_n - y_1}{n - 1}, \qquad \hat y^{\text{saisonal}}_{n+h} = y_{n+h-m\lceil h/m\rceil}`} />

Mit den Testwerten y und den Prognosen ŷ für T Monate gilt:

<Formula tex={String.raw`\text{MAE} = \frac1T\sum_t |y_t - \hat y_t|, \qquad \text{RMSE} = \sqrt{\frac1T\sum_t (y_t - \hat y_t)^2}, \qquad \text{MAPE} = \frac1T\sum_t \frac{|y_t - \hat y_t|}{|y_t|}`} />

<Formula tex={String.raw`\text{MASE} = \frac{\text{MAE}}{\frac{1}{n-m}\sum_{t=m+1}^{n} |y_t - y_{t-m}|}`} />

**Fazit:** Die einfachste Regel, die das Muster der Daten respektiert, hier „gleicher Monat im Vorjahr“, legt die Latte.
Bewerte Prognosen immer an einem Fenster, das nach den Trainingsdaten liegt, und gib einen Fehler im Vergleich zu einer
Baseline an, nicht allein.
