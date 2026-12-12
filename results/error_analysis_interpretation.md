# Error analysis: interpretation

Final model: TF-IDF (unigrams + bigrams) + LinearSVC (C = 1, class_weight = "balanced"), evaluated once
on the 10,000-review test set. It made **523 errors (5.23%)**:
- **243 false positives (FP):** negative reviews predicted positive, out of 2,153 negatives (11.29%).
- **280 false negatives (FN):** positive reviews predicted negative, out of 7,847 positives (3.57%).

All figures are from `results/error_analysis_summary.json`. Examples are from `results/error_examples.md`
and `results/misclassified_reviews.csv`, and are identified by `source_row`.

## 1. Most errors sit next to the excluded 3-star boundary

| Star rating | Reviews | Errors | Error rate |
|---|---:|---:|---:|
| 1 | 1,495 | 102 | 6.82% |
| 2 | 658 | 141 | **21.43%** |
| 4 | 1,312 | 154 | **11.74%** |
| 5 | 6,535 | 126 | 1.93% |

- 2-star and 4-star reviews are 20% of the test set but **56% of all errors (295 of 523)**.
- 58% of the false positives are 2-star reviews, and 55% of the false negatives are 4-star reviews.
- These reviews are lukewarm by nature. A 2-star review often still praises something ("I liked the fun colors
  and fit of the glove, but it tears easy", source_row 220485), and a 4-star review often lists a complaint
  ("Only thing is clamp isn't tight", 389302).
- Dropping the 3-star reviews removes the most neutral text, but the binary labels still cut through a
  continuum of opinion. The model is least reliable exactly where the label itself is least clear-cut.

## 2. Mixed reviews with contrast words are about three times as error-prone

| Contrast word in review ("but", "however", "although", "though", "except", "unfortunately", "yet") | Reviews | Error rate |
|---|---:|---:|
| Present | 2,454 | **10.19%** |
| Absent | 7,546 | 3.62% |

- Many errors praise one aspect and criticise another. TF-IDF adds up the evidence from every word, so it
  cannot tell which part the reviewer cared about most. Examples:
  - "These were perfect! They are bendable and fit her face perfectly. However, … one of the lenses shattered"
    (1-star, predicted positive, 184990).
  - "Great product terrible Amazon response" (4-star, predicted negative, 449189).
- A related case: the praise or complaint is about something other than the product, such as shipping,
  the seller or a price match. "The game was in great condition and arrived on time" pulled a 2-star review
  positive (7179).

## 3. Negation is handled only partly

| Negation word in review (not, no, never, don't, doesn't, didn't, isn't, wasn't, …) | Reviews | Error rate |
|---|---:|---:|
| Present | 4,074 | **8.27%** |
| Absent | 5,926 | 3.14% |

- **What works:** bigrams capture short negations. "not worth" is a strong negative feature and "not bad" a
  strong positive one (`results/top_coefficients.csv`).
- **What fails:** longer or nested negation is lost, as in "Doesn't change a bad mattress to a good one, but
  definitely helps" (5-star, predicted negative, 66736). "not" on its own is the single most negative
  feature, so any review containing it leans negative regardless of what is negated.
- This is a known limit of a bag-of-n-grams model, which has no notion of word order beyond two words.

## 4. Longer reviews are harder

| Length (words in cleaned text) | Reviews | Error rate |
|---|---:|---:|
| 1–5 | 1,165 | 2.32% |
| 6–20 | 3,329 | 4.33% |
| 21–50 | 3,219 | 5.44% |
| 51–100 | 1,558 | 7.25% |
| 101+ | 729 | **8.78%** |

- The median misclassified review has 31 words; the median correct one has 23.
- Long reviews tend to tell a story, mixing positives, negatives, background and advice, so the net weight of
  their words is closer to zero.
- Reviews containing a question mark are also unusually error-prone: 16.50% across 200 reviews. These are
  often usage questions rather than opinions, e.g. "Not comfortable how do the magnets go…?" (277833).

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

## 6. Factors that did not matter

- **Returns and refunds:** mentioning a return or refund made no meaningful difference (4.58% vs 5.25%).
- **Rating-only titles:** reviews whose title was a rating-only phrase such as "Five Stars" (removed from the
  text during preprocessing) had a slightly *lower* error rate, 3.59% vs 5.48%. These tend to be short,
  simple reviews, and removing the leaky title did not leave them unclassifiable.

## Summary

- **Accuracy is high overall but uneven.** It is very high for clear-cut 1-star and 5-star reviews, and
  weakest for 2-star and 4-star reviews, mixed opinions, complex negation and long reviews.
- **Errors are mostly low-confidence near-misses.** Many of the most confident errors are mislabelled
  reviews rather than real mistakes.
- **The causes are structural.** The weaknesses come from TF-IDF + LinearSVC treating text as an unordered
  bag of words and bigrams.
- **Possible improvements:**
  - Trigrams, to capture longer negations.
  - Separating opinions about the product from opinions about shipping or the seller.
  - A context-aware model that reads word order, such as a fine-tuned transformer.
  - None of these would fix the label noise.
