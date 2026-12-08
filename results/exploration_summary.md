# Exploration summary

## Dataset fingerprint
- URL: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Health_and_Personal_Care.jsonl.gz
- File: Health_and_Personal_Care.jsonl.gz
- Size: 69,510,493 bytes
- SHA256: `e2aa4fb0231318feb64e75dab905463414f14b7b4f3c547881782c000e36612c`
- Total reviews: 494,121
- Columns: asin, helpful_vote, images, parent_asin, rating, text, timestamp, title, user_id, verified_purchase
- Required columns valid: True

## Rating distribution

| rating | count |
|---|---|
| 1.0 | 69,564 |
| 2.0 | 28,895 |
| 3.0 | 36,949 |
| 4.0 | 57,000 |
| 5.0 | 301,713 |

## Counts
- Missing titles (None/absent): 0
- Empty/whitespace titles: 0
- Missing text (None/absent): 0
- Empty/whitespace text: 249
- Positive (4-5): 358,713
- Negative (1-2): 98,459
- Neutral (3): 36,949
- Original non-neutral: 457,172 (negative 98,459 = 21.5365%, positive 358,713 = 78.4635%)

## Duplicates
- Fully identical rows: 4,381 groups, 5,130 surplus rows
- Exact duplicate reviews (user_id, asin, timestamp, title, text): 4,382 groups, 5,131 surplus rows; 0 groups with conflicting ratings, 0 with conflicting sentiment labels
- Looser (user_id, asin, text), info only: 4,382 groups, 5,131 surplus rows
- Identical raw text: 8,934 distinct texts repeated; 48,019 rows share text

### Top 10 repeated texts

| count | text (first 200 chars) |
|---|---|
| 1,033 | Good |
| 934 | Great product |
| 889 | Great |
| 632 | Works great |
| 625 | Love it |
| 523 | good |
| 468 | Good product |
| 403 | Excellent |
| 396 | Perfect |
| 392 | great |
