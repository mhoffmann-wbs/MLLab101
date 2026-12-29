<script>
	import Simulation from './Simulation.svelte';
	import OneHot from './OneHot.svelte';
	import TargetEncoding from './TargetEncoding.svelte';
	import Hashing from './Hashing.svelte';
	import NativeSplits from './NativeSplits.svelte';
	import Cyclical from './Cyclical.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

A linear model multiplies numbers by weights, but "district" is a name: Harbour, Hillside, Market, Station. Before
the model can use it, you have to turn the name into numbers. This is **encoding**, and the way you do it decides
what the model can learn. This page covers four encoders, each with its own simulation: **ordinal** (one number per
category), **one-hot** (one 0/1 column per category), **target encoding** (each category replaced by the mean
target of its rows) and **feature hashing** (columns chosen by a hash function). Then come trees that need no
encoding at all, **native categorical splits**, and **cyclical** features such as the hour of the day.

The first two use the same 40 flats in four districts. Rent grows with size, and each district adds its own premium.

---

## Ordinal encoding

An ordinal encoder gives each category a whole number: 0, 1, 2, 3. The model gets one new column and one weight w₂,
so a district is shifted by w₂ × its code. Since the codes are fixed, the only thing you choose is the **order**:
which district gets 0, which gets 1, and so on. scikit-learn's `OrdinalEncoder` sorts the names alphabetically unless
you pass your own order with `categories=[...]`.

In the **You** mode you are the encoder. Drag the districts between the codes. Every time you change the order, the
model rent ~ size + code is fitted again, and you see its four parallel lines, one per district. The equal steps
between the codes mean equal steps between the lines, so the order decides whether the lines can follow the dots.

<Simulation />

Switch to **Algorithm** and press play: the algorithm tries all 4! = 24 orders and keeps the best. It starts with
the alphabetical order, which gets R² = 0.735, and ends with Station &lt; Market &lt; Harbour &lt; Hillside at
R² = 0.953. Even that order stays below one-hot encoding (0.968), because no order can make the three steps between
neighbouring districts unequal.

Notice that the search needed the rents to find the best order. An ordinal code is an assumption you bring along,
and this time the data had to tell you which one to make. Target encoding, further down, takes that idea further.

Switch the example to **Energy class** for a category that does have an order. The classes run from A (best) to G,
and each step down costs roughly the same rent. They start in a scrambled order: put them in the order you know. No
search is needed here, because the order comes from the meaning of the labels, not from the rents, and you hand it to
`OrdinalEncoder(categories=[["A", …, "G"]])`. A and G have only one training flat each, so the score is the RMSE on 36
test flats. In **Algorithm** mode you compare the ordinal code with one-hot:

- **ordinal A–G**: one column, and every step down the scale costs the same (about 66 €). A and G follow the trend of
  all classes: 61 € on the test flats.
- **one-hot**: seven columns. It fits the training flats best (44 €), but A and G each follow their single flat, and
  on the test flats the error rises to 80 €.

With a real order, an ordinal code needs fewer weights, and it helps exactly where one-hot is weakest: at the rare
levels.

<TryThis>

- Start from the alphabetical order. How much does the code add to size alone (R² = 0.515)?
- Swap two neighbouring districts and watch R². Which swap helps most?
- Find an order that scores 0.953. Then reverse it completely. Why is the score exactly the same, and what happens to the sign of the code's weight?
- In **Algorithm** mode, look for pairs of equal bars. How many different scores are there among the 24 orders?
- Switch to **Energy class** and put the classes in order. Do you reach `OrdinalEncoder`'s test RMSE? Does it matter whether you go from A to G or from G to A?
- Start from A to G and swap only A and G. Why does moving two rare classes hurt the test error so much (from 61 € to 134 €)?
- In **Algorithm** mode, reveal the true premiums and compare the shifts of A and G under both encoders.

</TryThis>

With codes 0, 1, …, K−1 the model is

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{size} + w_2\,\text{code}(\text{district}),\qquad \text{code} \in \{0, 1, \dots, K-1\}`} />

so neighbouring categories are always w₂ apart. Ordinal encoding is the right choice when the categories really
have an order with roughly even steps, such as energy class A–G (the second example above), school grades or "small / medium / large". It is
also fine for **tree models**: a tree splits on "code ≤ 1.5" and does not care about the spacing, and with enough
splits it can isolate any category regardless of the order.

---

## One-hot encoding

One-hot encoding gives each district its own column: 1 for flats in that district, 0 otherwise. Each column has its
own weight, so the model learns a free shift per district, with no order and no spacing imposed.

In the **You** mode you are the model. Each district's line has a dot: drag it up or down to set that district's
level. The slider sets the slope, which all four lines share. The scoreboard compares your RMSE with least
squares. At the start all four lines lie on top of each other: that is the model with size alone.

<OneHot />

In **Algorithm** mode, least squares fits the slope and the four shifts at once. The table shows the encoded rows,
the bars the learned shifts. The "show the true premiums" switch reveals what the rents were generated with, to
compare.

Drop the first column and Harbour becomes the baseline: the intercept now describes Harbour, and every other
coefficient is a difference from Harbour. Keep all four columns and they always add up to 1, the same information as
the intercept (the _dummy variable trap_). The fit stays the same in both cases, only the way the shift is split
between intercept and columns changes.

Switch the example to **Rare & new districts** for the two problems one-hot runs into in practice. Three of the eight
districts have only one or two training flats, so their weights follow those few flats. And Newfield does not appear
in training at all: when its first flat comes in, the encoder has no column for it. The score is the RMSE on 29 test
flats.

In the **You** mode you are the encoder: click a district to give it its own column or put it into a shared "other"
column. An unknown district like Newfield also goes into "other", or gets all zeros if you have not made an "other"
column. In **Algorithm** mode, `OneHotEncoder` does the same with two settings:

- `min_frequency=k` puts every district with fewer than k training flats into one "infrequent" column.
- `handle_unknown` decides what happens to a district it has never seen: `"error"` (the default) refuses, so the
  model crashes on the first flat in Newfield; `"ignore"` gives it a row of zeros, and the model predicts with the
  intercept alone; `"infrequent_if_exist"` puts it into the infrequent column, next to the rare districts.

With one column per district and zeros for Newfield the test RMSE is 92 €. Grouping the rare districts brings it to
85 €, and sending Newfield to the infrequent column as well brings it to 61 €. That works here because the rare
districts and the new one are alike: small districts on the outskirts. Grouping is an assumption too. In the energy
example above, merging the rare classes A and G would have put the best and the worst class into one column.

<TryThis>

- Separate the four lines by eye until the RMSE drops below 60 €. Which district did you move furthest, and in which direction?
- Get within 1 € of the algorithm's RMSE. Do you need to change the slope as well, or only the levels?
- In **Algorithm** mode switch between dropping nothing and dropping the first column. Which numbers change and which stay the same? Reveal the true premiums and compare them with the "vs. Market" column.
- Switch to **Rare & new districts**. Which districts would you put into "other"? Try to beat `min_frequency=3`.
- Put only Brookside, the district with a single flat, into "other". What happens to Newfield's shift, and why?
- In **Algorithm** mode set `handle_unknown` to `"error"`, then to `"ignore"`. Where does the Newfield dot go with zeros, and which rent does that stand for?

</TryThis>

With one-hot encoding the model has a weight β_k for every district, and the indicator [district = k] is 1 for
that district and 0 otherwise:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{size} + \sum_{k} \beta_k\,[\text{district} = k]`} />

With all K columns the indicators add up to 1, so b and the β_k can be shifted against each other without changing
a prediction. With one column dropped, the redundancy is gone. One-hot is the default for categories without an
order, as long as there are not too many of them: every category costs a column, and a category with only a handful
of rows gets a weight fitted to those few rows.

---

## Target encoding

Some categories have hundreds of levels: streets, postcodes, product IDs. One-hot then gives you hundreds of
columns, many of them for levels with only one or two rows. **Target encoding** gives you a single column instead:
each level is replaced by the mean target of its rows, here the mean rent on that street.

The new data are 200 flats on 100 streets, and a few streets are far more common than the rest. The first 120 flats
are the training set and cover 61 streets, more than half of them (34) with a single flat. The remaining 80 flats are the test set.
The model is again rent ~ size + one encoded column, and the score that counts is R² on the test flats.

A raw mean from one or two flats is mostly noise, so the encoder **smooths** it: it adds m pseudo-flats at the overall
mean rent. A street with many flats keeps its own mean, a street with one flat moves most of the way to the overall
mean. The second choice is which rows the encoding is computed from. **In-sample** means each training flat is
encoded with a mean that includes its own rent. **5 folds** means the training flats are split into five blocks, and
each block is encoded with means from the other four.

In the **You** mode you pick both. The scatter plot shows each training street's raw mean against its encoded value:
on the diagonal nothing is smoothed, on the horizontal line everything is. The bars show R² on the training flats and
on the test flats, next to size alone and one-hot with 61 columns.

<TargetEncoding />

Start in-sample with m = 0. The training R² jumps from 0.55 to 0.77, but the test R² falls to 0.43, below size alone
(0.59). The table shows why: a street with one flat is encoded as exactly that flat's rent, so in training the
column seems to know the answer. This is **target leakage**, the same trap as in the _Data leakage_ module, built
into the feature. Smoothing softens it, but in-sample the test score never gets past size alone.

Switch to 5 folds and the training R² drops back to an honest 0.57, while the test R² rises to 0.62. Now the
encoding is a real feature: it carries what the other flats on the street say, not the flat's own rent.

In **Algorithm** mode, `TargetEncoder` does both on its own. `fit_transform` encodes the training rows with
cross-fitting (5 folds), and with `smooth="auto"` it picks the amount of smoothing for each street from the data. New
flats are encoded with `transform`, which uses the means of all training flats; a street never seen in training gets
the overall mean. Test R²: 0.611, better than one-hot (0.563) and size alone, with one column instead of 61.

<TryThis>

- In-sample, move m from 0 to 100. What happens to the training R² and the test R², and why do they get closer?
- Switch to 5 folds and find the m with the best test R². Can you beat `TargetEncoder`'s automatic choice?
- Look at the table with m = 0. Find a street with a single flat and compare its encoding in-sample and with 5 folds.
- In the scatter plot, which streets move most when you raise m: those with large or small circles?
- One-hot fits the training flats best of all. Why does it do worst of the three encoders on the test flats?

</TryThis>

With m pseudo-flats, a street k with n_k flats and mean rent ȳ_k is encoded as

<Formula tex={String.raw`\text{enc}(k) = \frac{n_k\,\bar{y}_k + m\,\bar{y}}{n_k + m}`} />

where ȳ is the overall mean. With `smooth="auto"` the weight of the street's own mean comes from the spread of the
target overall (σ²) and within the street (s_k², the sum of squared deviations from ȳ_k):

<Formula tex={String.raw`\text{enc}(k) = \lambda_k\,\bar{y}_k + (1 - \lambda_k)\,\bar{y},\qquad \lambda_k = \frac{n_k\,\sigma^2}{n_k\,\sigma^2 + s_k^2 / n_k}`} />

A street with many flats that agree with each other gets λ close to 1. A street with a single flat has s_k² = 0 and
gets λ = 1 as well, which is why the cross-fitting matters even with automatic smoothing.

---

## Feature hashing

Target encoding needs the target, and one-hot needs a list of all categories, the **vocabulary**. With millions of
categories (words, user IDs, URLs) or with categories that keep appearing, that list itself becomes the problem.
**Feature hashing** (the hashing trick) does without it. A hash function turns the text `street=S042` into a large
number, and that number modulo `n_features` is the column. Nothing is stored, every new street gets a column
straight away, and the number of columns is fixed in advance.

The price is **collisions**: with fewer columns than categories, several streets share a column and therefore one
coefficient. With `alternate_sign`, the hash also gives each category a sign, +1 or −1, so streets that collide
cancel out on average instead of piling up.

The flats are the same as above. With up to 1024 columns and only 120 training flats, plain least squares becomes
unstable, so every model in this section is `Ridge(alpha=3)`, a lightly regularised linear regression, the usual
partner of hashed features. With it, one-hot also does better than above: test R² 0.651 instead of 0.563.

In the **You** mode, choose `n_features` and `alternate_sign`. The list shows which streets share a column; a minus
sign marks streets that add −1. In **Algorithm** mode, every setting is tried and the best one is shown.

<Hashing />

- **4 columns:** 61 streets in 4 columns, about 15 per coefficient. The model can only tell four mixtures of streets
  apart: test R² 0.628, better than size alone (0.588), worse than one-hot.
- **16 columns:** 15 columns used, still every street shares its column: 0.628.
- **128 and 256 columns:** most streets have a column of their own, and test R² rises to 0.670, as good as one-hot
  (0.651), with no vocabulary at all. A few streets of the test set that never appeared in training land on a column
  learned from other streets; with one-hot they would get zeros.
- **1024 columns:** almost no collisions left (two streets share a column), and the result is the same as one-hot,
  0.649.
- **`alternate_sign` off** is worse here at almost every size (0.58–0.63). The sign matters most when a row has many
  hashed features, such as the words of a text: words that collide then cancel out on average instead of piling up.

<TryThis>

- Start at 4 columns and double them step by step. From which `n_features` on does hashing match one-hot?
- At 32 columns, find a column with streets of the test set only. What does the model predict for flats on those streets?
- Switch `alternate_sign` off at 64 columns. Does any street move to another column, or do only the signs change? What happens to the test R²?

</TryThis>

The column and the sign of category x, with h a 32-bit hash (MurmurHash3 in scikit-learn):

<Formula tex={String.raw`\text{column}(x) = |h(x)| \bmod n_\text{features}, \qquad \text{sign}(x) = \begin{cases} -1 & h(x) < 0 \\ +1 & \text{otherwise} \end{cases}`} />

In scikit-learn this is `FeatureHasher(n_features=..., input_type="dict")` for dicts such as `{"street": "S042"}`, or
`input_type="string"` for lists of tokens. For text, `HashingVectorizer` does the same with words.

---

## Trees without encoding: native categorical splits

Everything so far was about linear models, which need numbers. A **decision tree** only asks questions such as
"size ≤ 68.5?", so it could in principle ask about a category directly: "is the district Hillside, Castle or Abbey?".
With the encodings above it cannot:

- with **ordinal codes** a question can only cut the code line, "code ≤ 4", so it always separates the first districts
  of the alphabet from the rest;
- with **one-hot** a question can only take one district against all the others.

`HistGradientBoostingRegressor`, scikit-learn's fast gradient boosting, can instead split a categorical feature
**natively**: any group of categories goes left, the rest goes right. Twelve districts can be split into two groups
in 2047 ways, too many to try at every node. The trick: sort the districts by their mean residual and only try the
cuts of that sorted list. For squared error this always contains the best grouping (Fisher, 1958), and it takes 11
tries instead of 2047.

The flats are new: twelve districts, and expensive and cheap ones alternate along the alphabet. In the **You** mode,
build the first question about the district yourself: send districts left or right and watch the share of the squared
error it removes. In **Algorithm** mode, the districts are sorted and the 11 cuts are tried one by one, from both ends
of the sorted list, as in scikit-learn.

<NativeSplits />

- **The first question:** the native split removes 34.3 % of the squared error. It puts the six expensive districts
  on one side, and no other grouping of the 2047 does better. The best cut of the alphabetical codes removes only
  5.9 %, the best single district with at least 20 flats 8.0 %.
- **100 trees with 31 leaves:** native splits reach a test R² of 0.937. One-hot gets close (0.915), ordinal codes stay
  at 0.864. The trees on ordinal codes and one-hot need many more questions on the district to carve out the same
  groups (491 and 248, against 232).
- **Stumps (2 leaves):** each tree asks a single question. With native splits, the third tree already asks the
  best question from above, and test R² reaches 0.939 after 100 trees. One-hot gets 0.774, ordinal codes 0.626.
- **After 10 trees** the gap is large: 0.776 for native splits, about 0.46–0.49 for the others with 31 leaves.

<TryThis>

- In the **You** mode, can you beat 34.3 %? Start from the alphabetical half (Abbey to Fairview) and move one district
  at a time.
- Send only Hillside left. How much does that remove, and why would scikit-learn refuse this question?
- Switch to 2 leaves per tree. Which encoding gains most from many trees, and which one never catches up?

</TryThis>

Native splits sort the categories c by their sum of gradients G_c and hessians H_c (for squared error: minus the sum of
residuals and the count). scikit-learn adds 10 to the count, so small categories are pulled towards 0, and categories
with fewer than 10 rows are left out of the sort and always go right:

<Formula tex={String.raw`\text{sort key}(c) = \frac{G_c}{H_c + 10}, \qquad \text{gain} = \frac{G_L^2}{H_L} + \frac{G_R^2}{H_R} - \frac{G^2}{H}`} />

In scikit-learn you pass `categorical_features=[False, True]` (or a boolean mask, or `"from_dtype"` for pandas
`category` columns). The column holds integer codes 0, 1, 2, … and at most 255 categories. LightGBM, XGBoost and
CatBoost have similar options.

---

## Cyclical features

Some numbers go round in a circle: the hour of the day, the weekday, the month. After hour 23 comes hour 0, after
December comes January. As a plain number, the hour says that 23:00 and 0:00 are 23 apart, the furthest two hours can
be. For a linear model that is a problem twice over: a single weight can only make the temperature climb or fall
through the day, and whatever it learns jumps back at midnight.

The fix is to put the hour on a circle. Each hour becomes two columns, the coordinates of its point on a clock face:

<Formula tex={String.raw`\text{hour} \;\mapsto\; \Big(\sin\tfrac{2\pi\,\text{hour}}{24},\; \cos\tfrac{2\pi\,\text{hour}}{24}\Big)`} />

Midnight sits at the top, 6:00 on the right, noon at the bottom, and 23:00 right next to 0:00. Below are temperature
readings: 36 at random hours over three days, for training, and two full days, for testing. Five hours have no training
reading at all.

In the **You** mode, the two weights of sin and cos are one arrow on the clock. Drag its tip: the arrow points to the
warmest hour, and its length is how far the temperature swings above and below the level b. The prediction for an hour
is the level plus the projection of the hour's point onto the arrow, and the right-hand chart draws it over two days in
a row.

<Cyclical />

In **Algorithm** mode, least squares fits each encoding to the training readings:

- **Raw hour**, one column: the line climbs from 10.2 °C at 0:00 to 16.9 °C at 23:00 and drops 6.7 °C at midnight.
  It can neither bend nor close the circle. Test RMSE 2.98 °C.
- **One-hot**, 24 columns: each hour gets its own value. That follows the training readings closely (train RMSE
  0.41 °C), but each hour learns only from its own readings, for nine hours a single one. The five hours without a reading get the
  intercept, 14.4 °C, even 1:00 and 2:00, which are among the coldest hours. Test RMSE 2.01 °C.
- **Sin & cos**, two columns: the fit finds the warmest hour at 14:59 and a swing of ±5.1 °C (the true values are
  15:00 and 5 °C). Every reading helps every hour, so the missing hours are no problem. Test RMSE 0.72 °C.

<TryThis>

- In **You** mode, turn the arrow until it points at the warmest readings. What hour is that, and how long does the arrow have to be?
- Set the arrow to zero length. What is the best level then, and what does that say about b?
- Point the arrow at 3:00 instead of 15:00. Why is the prediction now exactly upside down?
- In **Algorithm** mode, switch between the three encodings and watch midnight in the right-hand chart. Which model jumps there?
- With one-hot, look at 1:00 and 2:00 on the clock (hollow points). What does the model predict there, and why?

</TryThis>

Written out, the two weights are an amplitude A and a peak hour h*, which is why they behave like one arrow:

<Formula tex={String.raw`\hat{y} = b + w_s \sin\tfrac{2\pi h}{24} + w_c \cos\tfrac{2\pi h}{24} = b + A\cos\tfrac{2\pi (h - h^*)}{24},\qquad A = \sqrt{w_s^2 + w_c^2}`} />

One pair of sin and cos gives one smooth wave per day. For other shapes, such as a morning and an evening rush hour,
add pairs with two or three cycles per day (these are the Fourier terms used for seasonality in Prophet), or use
periodic splines, `SplineTransformer(extrapolation="periodic")`. Months take a period of 12, weekdays 7. Trees can split
the raw hour directly, but they still treat 23:00 and 0:00 as far apart.

---

## Which encoder when?

- **Ordinal**: the categories have a real order with roughly even steps, or the model is a tree.
- **One-hot**: no order and a moderate number of categories. The safe default for linear models, neural networks
  and distance-based models.
- **Rare and new categories**: group the rare ones (`min_frequency`, `max_categories`), which only makes sense for
  categories that are alike, and set `handle_unknown` so that a new category does not crash the model. For ordered
  categories, an ordinal code is usually the better fix.
- **Cyclical (sin & cos)**: values that go round, such as hour, weekday or month, in linear and distance-based models.
- **Target encoding**: many categories, many of them rare. Always cross-fit the training rows (`fit_transform`),
  never `fit` and then `transform` on the same rows.
- **Feature hashing**: huge or open-ended sets of categories (words, IDs, URLs), or when you cannot keep a
  vocabulary. Choose `n_features` well above the number of categories you expect, and use a regularised model.
- **Native categorical splits**: gradient-boosted trees (`HistGradientBoostingRegressor`/`Classifier`, LightGBM)
  with a category without order. Pass integer codes and `categorical_features`; no encoding needed.

**Takeaway:** an encoding is an assumption. An ordinal code assumes an order and equal steps, one-hot assumes nothing
but costs a column per category, and target encoding borrows from the target, which is powerful as long as a row
never sees its own answer.
