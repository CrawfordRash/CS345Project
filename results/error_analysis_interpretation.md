# Error analysis: interpretation

Final model: TF-IDF (unigrams + bigrams) + LinearSVC (C = 1, class_weight = "balanced"), evaluated once
on the 10,000-review test set. It made **523 errors (5.23%)**:
- **243 false positives (FP):** negative reviews predicted positive, out of 2,153 negatives (11.29%).
- **280 false negatives (FN):** positive reviews predicted negative, out of 7,847 positives (3.57%).

All figures are from `results/error_analysis_summary.json`. Examples are from `results/error_examples.md`
and `results/misclassified_reviews.csv`, and are identified by `source_row`.

**A note on method.** Negative reviews are misclassified about three times as often as positive ones. Any
feature that is more common in negative reviews would therefore look "error-prone" overall, even if it had
no effect of its own. To avoid this class-mix effect, every comparison below is shown **within each true
label** (negative reviews only, and positive reviews only).

## 1. Most errors sit next to the excluded 3-star boundary

| Star rating | Reviews | Errors | Error rate |
|---|---:|---:|---:|
| 1 | 1,495 | 102 | 6.82% |
| 2 | 658 | 141 | **21.43%** |
| 4 | 1,312 | 154 | **11.74%** |
| 5 | 6,535 | 126 | 1.93% |

- Rating is already a within-label comparison: 1★ vs 2★ are both negative, and 4★ vs 5★ are both positive.
- Within each label, the milder rating is far harder: a 2★ review is about 3 times as error-prone as a 1★
  review, and a 4★ review about 6 times as error-prone as a 5★ review.
- 2-star and 4-star reviews are 20% of the test set but **56% of all errors (295 of 523)**.
- These reviews are lukewarm by nature. A 2-star review often still praises something ("I liked the fun colors
  and fit of the glove, but it tears easy", source_row 220485), and a 4-star review often lists a complaint
  ("Only thing is clamp isn't tight", 389302).
- Dropping the 3-star reviews removes the most neutral text, but the binary labels still cut through a
  continuum of opinion.

## 2. Mixed reviews with contrast words are harder for both classes

Contrast words are "but", "however", "although", "though", "except", "unfortunately" and "yet".

| Error rate | Negative reviews | Positive reviews |
|---|---:|---:|
| Contrast word present | **17.40%** (661) | **7.53%** (1,793) |
| Absent | 8.58% (1,492) | 2.40% (6,054) |

- The effect holds within both labels: about 2 times the error rate for negative reviews and about 3 times
  for positive ones. It is a real effect, not a class-mix artifact.
- Many errors praise one aspect and criticise another. TF-IDF adds up the evidence from every word, so it
  cannot tell which part the reviewer cared about most. Examples:
  - "These were perfect! They are bendable and fit her face perfectly. However, … one of the lenses shattered"
    (1-star, predicted positive, 184990).
  - "Great product terrible Amazon response" (4-star, predicted negative, 449189).
- A related case: the praise or complaint is about something other than the product, such as shipping,
  the seller or a price match. "The game was in great condition and arrived on time" pulled a 2-star review
  positive (7179).

## 3. Negation words act as a negative signal: they help on negative reviews and hurt on positive ones

Negation words include not, no, never, don't, doesn't, didn't, isn't, wasn't, and similar.

| Error rate | Negative reviews | Positive reviews |
|---|---:|---:|
| Negation word present | 7.70% (1,650) | **8.66%** (2,424) |
| Absent | **23.06%** (503) | 1.29% (5,423) |

- Looked at overall, negation seems to make errors more likely: 8.27% vs 3.14%. Splitting by label shows
  that this is mostly a class-mix effect, and that the true pattern goes in opposite directions:
  - **In negative reviews, a negation word makes the review *easier*.** The model has learned "not" as its
    single strongest negative feature (`results/top_coefficients.csv`), so negative reviews that contain it
    are usually classified correctly. Negative reviews *without* any negation word are the hard ones
    (23.06% error), because they must be recognised from other words alone.
  - **In positive reviews, a negation word makes the review much harder** (8.66% vs 1.29%). The model reads
    "not" as negative even when what is negated is a complaint: "not bad", "no problems", "doesn't leak".
    Bigrams rescue a few common cases ("not bad" is a strong *positive* feature), but longer or less common
    phrasings are lost, as in "Doesn't change a bad mattress to a good one, but definitely helps" (5-star,
    predicted negative, 66736).
- In short, the model treats negation words largely as standalone negative cues rather than understanding
  what they negate. This is a known limit of a bag-of-n-grams model, which ignores word order beyond two words.

## 4. Longer reviews are harder for both classes

| Length (words in cleaned text) | Negative reviews | Positive reviews |
|---|---:|---:|
| 1–5 | 8.20% | 1.63% |
| 6–20 | 8.69% | 3.16% |
| 21–50 | 10.13% | 3.94% |
| 51–100 | 14.53% | 4.69% |
| 101+ | **23.78%** | **5.12%** |

- The error rate rises steadily with length within both labels, so this is a real effect. It is strongest
  for negative reviews, where nearly 1 in 4 reviews over 100 words is misclassified.
- Long reviews tend to tell a story, mixing positives, negatives, background and advice, so the net weight of
  their words is closer to zero. A long negative review typically contains plenty of positive words
  ("great", "perfect") on the way to its complaint.
- Reviews containing a question mark are also harder within both labels: 20.93% vs 10.89% for negative
  reviews, and 13.16% vs 3.43% for positive ones. These are often usage questions rather than opinions,
  e.g. "Not comfortable how do the magnets go…?" (277833).

## 5. The most confident errors are mostly rating–text contradictions, not model failures

- Most errors are near-misses: **397 of 523 (76%) have |decision score| < 0.5**, and only 30 have
  |score| ≥ 1.0.
- Reading those 30 high-confidence errors, about half have text that plainly contradicts the star rating:

| source_row | Stars | Review text (excerpt) | Model's prediction |
|---|---|---|---|
| 478380 | 2★ | "good" | positive |
| 20694 | 1★ | "Excellent" | positive |
| 371028 | 1★ | "Excellent, perfect just what I ordered, thanks!" | positive |
| 231589 | 5★ | "They fall apart after 2 to 3 uses. Do not buy." | negative |
| 160345 | 5★ | "No" | negative |
| 285863 | 5★ | "Wouldn't recommend / To small" | negative |

- In these cases the model's prediction matches the text, and the **label is what is wrong**, most likely
  because the reviewer clicked the wrong number of stars.
- This label noise sets a ceiling on accuracy that no text-only model can exceed. Some reported errors are
  arguably correct predictions.

## 6. Two smaller findings

- **Return and refund words are a strong negative cue, with the same two-sided effect as negation.**
  - Overall the error rate looked unaffected (4.58% vs 5.25%), but that hid two opposite effects.
  - None of the 221 negative reviews that mention a return or refund was misclassified (0.00%).
  - 12 of the 41 positive reviews that mention one were (29.27%), e.g. "Amazon would not do a price match, so
    this item was returned. Great product…" (4-star, predicted negative, 449189).
  - The positive group is small (41 reviews), so this figure is less certain than the others.
- **Rating-only titles had no effect.** Reviews whose title was a rating-only phrase such as "Five Stars"
  (removed from the text during preprocessing) were classified about as accurately as other reviews:
  10.40% vs 11.38% among negative reviews, and 2.35% vs 3.77% among positive ones. Removing the leaky title
  did not leave them unclassifiable.

## Summary

- **Accuracy is high overall but uneven.** Within each label, the model is weakest on:
  - milder ratings: 2★ and 4★
  - mixed opinions with contrast words
  - long reviews
  - reviews containing questions
- **Negation is the clearest example of the bag-of-words limitation.** The model relies on "not" as a
  negative cue. That helps it on negative reviews and makes it misread positive reviews that negate a
  complaint.
- **Errors are mostly low-confidence near-misses.** Many of the most confident errors are mislabelled
  reviews rather than real mistakes.
- **Possible improvements:**
  - Trigrams, to capture longer negations.
  - Separating opinions about the product from opinions about shipping or the seller.
  - A context-aware model that reads word order, such as a fine-tuned transformer.
  - None of these would fix the label noise.
