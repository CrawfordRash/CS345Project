# Error analysis examples

Test set: 10000 reviews, 523 errors (243 FP, 280 FN), error rate 0.0523.

## Error rate by star rating

| rating | reviews | errors | error_rate |
|---|---|---|---|
| 1 | 1495 | 102 | 0.0682 |
| 2 | 658 | 141 | 0.2143 |
| 4 | 1312 | 154 | 0.1174 |
| 5 | 6535 | 126 | 0.0193 |

## Error rate by length (words in cleaned text)

| length_bin | reviews | errors | error_rate |
|---|---|---|---|
| 1-5 | 1165 | 27 | 0.0232 |
| 6-20 | 3329 | 144 | 0.0433 |
| 21-50 | 3219 | 175 | 0.0544 |
| 51-100 | 1558 | 113 | 0.0725 |
| 101+ | 729 | 64 | 0.0878 |

## Errors by confidence (|decision_score|: high >= 1.0, medium 0.5-1.0, low < 0.5)

| error_type | high | medium | low |
|---|---|---|---|
| FP | 11 | 50 | 182 |
| FN | 19 | 46 | 215 |

## Flag comparison (error rate when flag is True vs False)

| flag | n True | errors True | rate True | n False | errors False | rate False |
|---|---|---|---|---|---|---|
| has_negation | 4074 | 337 | 0.0827 | 5926 | 186 | 0.0314 |
| has_contrast | 2454 | 250 | 0.1019 | 7546 | 273 | 0.0362 |
| title_was_rating_only | 1309 | 47 | 0.0359 | 8691 | 476 | 0.0548 |
| mentions_return_refund | 262 | 12 | 0.0458 | 9738 | 511 | 0.0525 |
| has_question_mark | 200 | 33 | 0.1650 | 9800 | 490 | 0.0500 |

Median words: errors 31.0, correct 23.0.

## Within-label comparisons (removes the class-mix effect)

Negative reviews are misclassified more often than positive ones overall, so each comparison below is repeated within each true label.

### negative (label 0): 2153 reviews, error rate 0.1129

| flag | n True | rate True | n False | rate False |
|---|---|---|---|---|
| has_negation | 1650 | 0.0770 | 503 | 0.2306 |
| has_contrast | 661 | 0.1740 | 1492 | 0.0858 |
| title_was_rating_only | 202 | 0.1040 | 1951 | 0.1138 |
| mentions_return_refund | 221 | 0.0000 | 1932 | 0.1258 |
| has_question_mark | 86 | 0.2093 | 2067 | 0.1089 |

| length_bin | reviews | errors | error_rate |
|---|---|---|---|
| 1-5 | 122 | 10 | 0.0820 |
| 6-20 | 702 | 61 | 0.0869 |
| 21-50 | 780 | 79 | 0.1013 |
| 51-100 | 406 | 59 | 0.1453 |
| 101+ | 143 | 34 | 0.2378 |

### positive (label 1): 7847 reviews, error rate 0.0357

| flag | n True | rate True | n False | rate False |
|---|---|---|---|---|
| has_negation | 2424 | 0.0866 | 5423 | 0.0129 |
| has_contrast | 1793 | 0.0753 | 6054 | 0.0240 |
| title_was_rating_only | 1107 | 0.0235 | 6740 | 0.0377 |
| mentions_return_refund | 41 | 0.2927 | 7806 | 0.0343 |
| has_question_mark | 114 | 0.1316 | 7733 | 0.0343 |

| length_bin | reviews | errors | error_rate |
|---|---|---|---|
| 1-5 | 1043 | 17 | 0.0163 |
| 6-20 | 2627 | 83 | 0.0316 |
| 21-50 | 2439 | 96 | 0.0394 |
| 51-100 | 1152 | 54 | 0.0469 |
| 101+ | 586 | 30 | 0.0512 |

- FP: 141/243 are 2-star (share 0.5802).
- FN: 154/280 are 4-star (share 0.5500).

## 15 most confident false positives (true negative, predicted positive)

- **source_row 478380** | FP | rating 2 | score 3.6200 | title: 'Two Stars'
  > good
- **source_row 371028** | FP | rating 1 | score 2.3655 | title: 'Excellent, perfect just what I ordered'
  > Excellent, perfect just what I ordered, thanks!  J M Kennard
- **source_row 20694** | FP | rating 1 | score 2.2364 | title: 'Excellent'
  > Excellent
- **source_row 316026** | FP | rating 1 | score 1.6360 | title: 'My son loves them!'
  > Just weren't what I had hoped they would be. I gave them to my son and he loves them.<br />Absorbent, good value for the money.
- **source_row 184990** | FP | rating 1 | score 1.2966 | title: 'Great, for a while!'
  > My daughter had eye surgery and was in need of some protective glasses to replace her metal eye patch. These were perfect! They are bendable and fit her face perfectly. However, she fell yesterday and one of the lenses shattered. Something to keep in mind!
- **source_row 185506** | FP | rating 2 | score 1.2226 | title: 'Good'
  > To heavy for your neck if u just had surgery<br />Good for your back
- **source_row 368592** | FP | rating 2 | score 1.1251 | title: "My son wasn't interested"
  > I got these for my 4 yo who is Autistic and non-verbal and loves sensory toys and objects he loves texture. His favorite to date for years now is the dimple toys he absolutely loves them and he has several different kinds from the house to the car. If your not familar with FatBrain let me put you on pricey but worth it and lasting. Back to these as soon as I washed them I let him have at them Dad …
- **source_row 7179** | FP | rating 2 | score 1.1167 | title: 'Nah.'
  > Game was just okay. Some of the things (like putting your cell phone down your partners pants) were tasteless. Other things were alright, but I can't say I'd recommend this for anyone who has been in a long relationship. Mine is going on 7 years. I can see how it may be a decent bedroom icebreaker for newer relationships possibly. The game was in great condition and arrived on time.
- **source_row 115194** | FP | rating 2 | score 1.1000 | title: 'I bought this for my mom so that she could ...'
  > I bought this for my mom so that she could take things from the kitchen to her room when no one else is home. She has a Cardinal brand walker. This tray fits perfectly on her walker. However, we thought that the non slip was permanently attached to the tray. It's not. We could have nought a cheaper tray and just cut out the non slip material ourselves.
- **source_row 441375** | FP | rating 2 | score 1.0877 | title: 'looks arnt everything'
  > well if your clavicle  is sticking up , and  your shoulder is dislocated , this brace makes it hurt more and its nothing you can sleep with . Better off getting vitamins like Turmeric Curcumin  Icredipure  Brand  and Hyaluronic Acid  Amazing  Formula Brand  and Whole Vitamin D milk , drink away  , after you start feeling better the brace is good for work , but you can only take so much of it . Hot…
- **source_row 193277** | FP | rating 2 | score 1.0719 | title: 'Buy it use it and write a review'
  > i purchase this item for my landlady she said “it worked very well it removed the clog slowly.”
- **source_row 407338** | FP | rating 1 | score 0.9357 | title: 'They fall out and move around'
  > They work fine whenever they decide to stick. Sometimes they move around, so you set them in one place, but maybe an hour or two goes by and they have either disappeared in your shirt or fallen out (embarrassingly). I just wish that they stayed in one place all day, because when they do, it actually works.
- **source_row 460649** | FP | rating 2 | score 0.9142 | title: 'The weight function is great and for people who like to have the automatic ...'
  > The weight function is great and for people who like to have the automatic download to your fitbit app, its nice. The problem is that the bodyfat % measurements are way off. I had mine professionally tested and it is 21%. The scale will measure me anywhere from 36%-39%. I obviously know that this isnt right, but for someone who gets caught in those numbers it can be very discouraging. I suggest yo…
- **source_row 57762** | FP | rating 2 | score 0.9031 | title: "Realized I'd rather push my glasses up all the time ..."
  > Realized I'd rather push my glasses up all the time than deal with carrying this around everywhere and reapplying it all the time.
- **source_row 220485** | FP | rating 2 | score 0.8826 | title: 'Good for light housework.'
  > I liked the fun colors and fit of the glove, but it tears easy and my hands sweat quickly in them.

## 15 most confident false negatives (true positive, predicted negative)

- **source_row 231589** | FN | rating 5 | score -2.9919 | title: 'Do not buy'
  > They fall apart after 2 to 3 uses. Do not buy.
- **source_row 70420** | FN | rating 4 | score -2.6389 | title: 'No change'
  > Disappointed does not make any change
- **source_row 487561** | FN | rating 4 | score -1.7146 | title: 'Not worth the money'
  > These didn't do what they are designed to do...it says repellent...its more like attracting...wasted my money..
- **source_row 285863** | FN | rating 5 | score -1.6626 | title: "Wouldn't recommend"
  > To small
- **source_row 23089** | FN | rating 4 | score -1.6578 | title: '🥸'
  > Dial too small, difficult to read.
- **source_row 324748** | FN | rating 5 | score -1.6228 | title: 'Not impressed'
  > Ok, but wouldn't order again
- **source_row 402055** | FN | rating 4 | score -1.5730 | title: "Worked great until it didn't"
  > I really was feeling a difference immediately,  then it just stopped working altogether after only about 10 uses.  Seems like good quality, but maybe a defective controller.
- **source_row 311888** | FN | rating 5 | score -1.5422 | title: 'Old Merchandise'
  > I will not buy these any longer. This is tge 2nd time I purcased & they will not burn. They're old & dry rotted.
- **source_row 19000** | FN | rating 4 | score -1.5105 | title: 'Product is ok but not as good as the first time'
  > Second time I bought this product, now it looks like has less scent and the bottle came open and half of the product was in the plastic bag. Quite disappointed. ...Maybe lost the scent due the open bottle?, maybe the deliverer just throw the package?
- **source_row 148433** | FN | rating 4 | score -1.4152 | title: 'Too hard'
  > Too hard. I guess it supposed to be that way, but I couldn’t handle it. So<br />I’ll return.
- **source_row 160345** | FN | rating 5 | score -1.4148 | title: 'No'
  > No
- **source_row 435818** | FN | rating 4 | score -1.2998 | title: 'Poor function of nozzle.'
  > Nozzle does not function after a couple uses. This is the 2nd time I have ordered this product  with the same result.
- **source_row 449189** | FN | rating 4 | score -1.2411 | title: 'Great product terrible Amazon response.'
  > Amazon would not do a price match, so this item was returned. Great product terrible Amazon response.
- **source_row 389302** | FN | rating 4 | score -1.2374 | title: 'Only thing wrong is clamp is not tight so hair doesnt slide out.'
  > Only thing is clamp isn't tight
- **source_row 120852** | FN | rating 5 | score -1.1267 | title: 'Tops do not easily open I baggage during travels.'
  > Tops do not easily open I baggage during travels.

## 10 borderline errors (lowest |decision_score|, FP and FN combined)

- **source_row 182510** | FN | rating 5 | score -0.0001 | title: 'Thought it was a 3 pack because of the picture'
  > Read quantities
- **source_row 217225** | FP | rating 1 | score 0.0006 | title: 'Very expensive  for Quality'
  > TO expensive  for quality received
- **source_row 66736** | FN | rating 5 | score -0.0028 | title: 'Good Product'
  > Doesn't change a bad mattress to a good one, but definitely helps.  I purchased the &#34;upgrade&#34;  of a previous Consumer Reports &#34;best buy&#34;, which did not hold its shape, sagged in only a few months (and is no longer even recommended by CR).  Mattress was from a major manufacturer and very expensive.  I could not afford another purchase.  This product definitely helped the back pain a…
- **source_row 277833** | FP | rating 1 | score 0.0031 | title: 'Directions for use?'
  > Not comfortable how do the magnets go, Dow it shoe or up?<br />Thank you<br />Anne
- **source_row 297948** | FN | rating 5 | score -0.0044 | title: 'Five Stars'
  > Cleaned up my dirty hat and made it look brand new.
- **source_row 319804** | FN | rating 4 | score -0.0062 | title: 'Decent shave. Comfortable in hand. 8 heads but no increase in torque. Attachments a mixed bag.'
  > Let me note up front that I don't have a bald head, and I won't be testing this for bald head shaving. I'm testing it as a shaver for the face.<br /><br />Like many of you who are reading this, I've used rotary blade cordless shavers for decades--mostly Norelco. These always feature three floating heads. I've always thought there must be something magical about three heads because that's what ever…
- **source_row 318522** | FP | rating 1 | score 0.0064 | title: 'Small but terrifying'
  > This machine is a disaster waiting to happen.
- **source_row 186874** | FN | rating 4 | score -0.0070 | title: 'Great Tone Match, But Bad Adhesive.'
  > I'm an adult, but it only recently occurred to me that bandaids are supposed to match people's skin tone--not my skin tone though... until now. This bandaid perfectly matches my skin. I originally bought another color that was too dark for me, and then purchased this one. The only problem is that these bandaids do not stick that well, which is a bummer. This bandaid typically falls off of me after…
- **source_row 399203** | FN | rating 4 | score -0.0070 | title: 'Four Stars'
  > no explanation necessary
- **source_row 318902** | FP | rating 1 | score 0.0074 | title: 'Possible mold'
  > I love the protein gummies and have ordered them multiple times. This is my first negative experience I ate one pack from the shipment on a Friday. I opened a pack today (Sunday) and the gummies looked molded.

## Interpretation

See `results/error_analysis_interpretation.md` (written by hand; this file is regenerated by `src/error_analysis.py`).
