<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Is this message spam? You glance at the words: "free", "win", "prize". Those words show up in spam far more often than in
normal mail, so you grow suspicious. A word like "meeting" pulls the other way. **Naive Bayes** turns that gut feeling
into arithmetic. For every word, count how often it appears in spam and how often in normal messages. To judge a new
message, start from how common spam is in general, then **multiply in one factor per word**: how much more (or less)
likely that word is in spam than in normal mail.

The method is called _naive_ because it pretends the words in a message are independent of each other once you know the
class. They are not ("free" and "prize" travel together), but the shortcut makes the model tiny: a table with one
probability per word and class. It trains in a single pass of counting and often works surprisingly well.

In the **You** mode you are the classifier. Pick a test message, then multiply in its words one at a time. Each word
brings its two probabilities from the table on the right, the ratio of both says which class it favours, and the bars
show the running balance between spam and not spam. Guess whenever you feel sure, even before the last word. The
scoreboard compares your hit rate with the classifier's. The last two messages are traps. Under **Compose your own** you can
build a message from the vocabulary: a word that appears several times is multiplied in several times, which is exactly
where the naive assumption can mislead.

<Simulation />

In **Algorithm** mode the table is learned from the 27 training messages. First the algorithm **counts** how often each
word appears in spam and in normal messages (step through the messages with the play buttons and watch the counts grow).
A raw count would be a problem: a word never seen in spam would get probability 0 there, and since probabilities are
multiplied, one such word would veto the whole class. **Laplace smoothing** adds a pseudo-count α to every word in every
class, so nothing is ever impossible. Slide α towards 0 and watch the probabilities of the unseen words collapse, and
with them the verdicts on the test messages below.

<TryThis>

- In **You** mode, go through the six messages. Before you multiply, guess. Which message does the classifier get wrong, and which word is to blame?
- Compose "free" three times and nothing else. How sure is the classifier? Is a message with "free" three times three times as suspicious as one with "free" once?
- Compose "win" and "friday". Which word wins? Now change α and see whether it still does.
- In **Algorithm** mode, set α = 0.01 and look at the message with a word from each side's "never" list. What happens to both classes?
- Set α = 3. Which probabilities get closer together, and what does that do to the posteriors?

</TryThis>

## Bayes' rule and the naive product

Bayes' rule turns "how likely are these words in spam" into "how likely is spam given these words". Write c for the
class and x for the message:

<Formula tex={String.raw`P(c \mid \mathbf{x}) = \frac{P(c)\,P(\mathbf{x} \mid c)}{P(\mathbf{x})}`} />

The naive assumption splits the message's probability into one factor per word occurrence w<sub>1</sub>, …, w<sub>m</sub>:

<Formula tex={String.raw`P(\mathbf{x} \mid c) = \prod_{i=1}^{m} P(w_i \mid c) \quad\Rightarrow\quad P(c \mid \mathbf{x}) \propto P(c) \prod_{i=1}^{m} P(w_i \mid c)`} />

The denominator is the same for both classes, so it drops out when you compare them. The probabilities of the two
classes are then normalised to sum to 1.

## The smoothed estimate

With n<sub>cw</sub> the number of times word w occurs in the training messages of class c, N<sub>c</sub> the total number
of word occurrences in class c, and |V| the vocabulary size:

<Formula tex={String.raw`P(w \mid c) = \frac{n_{cw} + \alpha}{N_c + \alpha\,|V|}`} />

With α = 1 this is classic Laplace smoothing. The class prior P(c) is the share of training messages in class c.

## Log space

Multiplying dozens of small numbers underflows quickly, so implementations add logarithms instead. The factors become
terms of a sum, and a word that occurs twice simply counts twice:

<Formula tex={String.raw`\log P(c \mid \mathbf{x}) = \log P(c) + \sum_{j} n_j \log P(w_j \mid c) + \text{const.}`} />

**Takeaway:** naive Bayes classifies by counting words per class and multiplying one probability per word. The
independence assumption is wrong but cheap, and the table it produces can be read directly. Smoothing keeps unseen words
from vetoing a class, and α controls how much you trust the counts.
