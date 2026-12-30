<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A sorting belt carries limes and lemons past a camera that measures two things for each fruit: its **size** and its
**yellowness**. Lemons tend to be bigger and yellower. A **neuron**, the building block of every neural network, makes
this call in three small steps. It multiplies each input by a **weight**, adds the results and a **bias**, and then
**fires**: it outputs 1 (lemon) if the sum is above 0, and 0 (lime) otherwise.

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2`} />

The points where z = 0 form a straight line. That line is the neuron's **decision boundary**: on one side it outputs 1,
on the other 0. The weight vector (w₁, w₂) is perpendicular to the line and points to the side of the 1s. The bias b
slides the line back and forth.

In the **You** mode, be the neuron. Set w₁, w₂ and b with the sliders, or drag the two handles to move the line. The
shaded side is where the neuron says "lemon", and fruit on the wrong side get a ring. Hover over or click a fruit to
send its numbers through the diagram of the neuron: each input times its weight, summed with the bias, then the step.

<Simulation />

Now switch to **Algorithm**. It starts from _your_ line and applies the **perceptron rule**, one fruit at a time in
belt order. If the fruit is on the right side, nothing happens. If it is on the wrong side, the line is pushed towards
it: the weights move by η·x in the direction of the fruit's class, and the bias by η. The old line is drawn faint, the
new one solid, and the table shows the numbers. One pass over all fruit is an **epoch**. The algorithm stops after the
first epoch in which nothing changed.

Every line that puts all the fruit on the right side scores 0, so reaching "0 misclassified" is the whole goal. The
algorithm stops at the _first_ such line it finds, which may hug one group closely. It does not look for the line with
the widest gap to both groups. That is the job of the support vector machine.

<TryThis>

- In the **You** mode, separate the limes from the lemons by hand until the scoreboard shows 0 misclassified. How many different lines work?
- Pick a bad line, for example by pressing **Swap the sides**, and let the algorithm run. How many epochs and updates does it need?
- Change the learning rate η and run again from the same start. Does the final line change? (From all weights 0 it would only be rescaled. From your line it can end up elsewhere.)
- Switch the fruit to **One stray lime**: a lime sits among the lemons. Can you get below 1 misclassified? Then run the algorithm and watch the epoch counter: why does it never stop on its own?
- With the stray lime, compare the algorithm's final line with the best line you can place by hand. Who wins?
- Switch the example to **Weight (g)** and run the algorithm on **raw** features. Step through the first epoch: where does the line go after the first update, and why does b hardly move?
- Switch the features to **standardised** and run again from the same line. How many updates are left? Then set η to 1 and compare both again.
- Back on raw features, lower η to 0.01. The rule now finishes after 33 epochs. Why does a smaller step help here? (Compare one update with the b of your start line.)

</TryThis>

---

## Grams and a score from 0 to 10

Switch the example to **Weight (g)**. A scale now replaces the size reading: each fruit's weight in grams, between 42
and 161, next to the same yellowness score from 0 to 10. Weight spreads about 21 times as much as yellowness (standard
deviation 40 g against 1.9) and sits around 94 g, far from 0. The task itself is no harder. A straight line still
separates the two kinds, and you can place one as easily as before.

The perceptron rule has a much harder time. Start from the default line, the vertical through 94 g, and play the
algorithm on **raw** features. The first fruit on the wrong side is a lemon of 86 g. It moves w₁ by η × 86, from 0.025
to 8.6, but the bias only by η = 0.1. The line z = 0 now sits at −b/w₁ ≈ 0.3 g, far to the left of every fruit. For
thousands of epochs the rule swings w₁ back and forth in large steps while b creeps down by 0.1 at a time. The last
update comes in epoch 3,202, after 10,249 updates. The playback shows the first two and the last two epochs in full and
jumps over the epochs in between.

Now switch the features to **standardised**. Each input becomes (value − mean) / standard deviation, so both sit around
0 and spread by about 1. Your line stays where it is; only its numbers change. The same rule from the same line is done
after 2 updates, in epoch 2. This is one reason why the inputs to a neural network are usually standardised first: a
learning step changes every weight by the same rule, and that only works well when all inputs are on a similar scale.

---

## The neuron in formulas

The neuron computes the score z and passes it through a step function:

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2, \qquad \hat{y} = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}`} />

For the learning rule, write the class as s = +1 for a lemon and s = −1 for a lime. A fruit is on the wrong side if
s·z ≤ 0. For such a fruit, and only for such a fruit, the rule moves the line:

<Formula tex={String.raw`\mathbf{w} \leftarrow \mathbf{w} + \eta\, s\, \mathbf{x}, \qquad b \leftarrow b + \eta\, s`} />

After an update, the fruit's score has moved towards the right sign, because s·z grows by η·s²·(‖x‖² + 1) &gt; 0. This is
stochastic gradient descent on the **perceptron loss** max(0, −s·z), which is 0 for a fruit on the right side. If the two
classes can be separated by a line at all, the rule is guaranteed to find one in a finite number of updates. If they
cannot, it never settles.

How many updates it needs depends on the shape of the data. Suppose some line separates the classes with a gap γ,
measured with (w, b) scaled to length 1, and no input vector (x₁, x₂, 1) is longer than R. Then, starting from all
weights 0, the rule makes at most

<Formula tex={String.raw`\text{updates} \le \left(\frac{R}{\gamma}\right)^2`} />
ight)^2`} />

updates. With raw grams R is 161, and the bias, whose input is always 1, has to do almost all the work of placing the
line. Standardising brings R down to 2.2 and puts the bias on the same footing as the weights.

**Takeaway:** one neuron is one straight line, and learning is nudging that line whenever a fruit is on the wrong side.
That is also its limit: anything that no single line can separate is out of reach for it. The next module shows the
classic example, and how a second layer of neurons gets around it.
