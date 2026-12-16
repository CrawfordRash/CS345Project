# Model comparison

CV = the same 5 stratified folds of `train.csv` for every model (macro F1, mean ± SD). Test = `test.csv` (10,000 reviews), used once at the end after the tuned model was chosen by CV.

| Model | CV macro F1 | Test accuracy | Test macro F1 | Test negative-class F1 |
|---|---:|---:|---:|---:|
| Majority class: DummyClassifier(strategy='most_frequent') | 0.4397 ± 0.0000 | 0.7847 | 0.4397 | 0.0000 |
| TfidfVectorizer() + LogisticRegression(max_iter=1000) | 0.8853 ± 0.0043 | 0.9270 | 0.8851 | 0.8157 |
| TfidfVectorizer() + LinearSVC(random_state=42), defaults | 0.8956 ± 0.0041 | 0.9305 | 0.8947 | 0.8333 |
| Tuned vectorizer + LinearSVC (GridSearchCV best, refit on train.csv) | 0.9214 ± 0.0036 | 0.9477 | 0.9231 | 0.8796 |

## Hypothesis

Pre-registered in `results/hypothesis.md`: Tuning will improve test macro F1 by about 2-3 points over the untuned LinearSVC.

- Untuned LinearSVC test macro F1: 0.8947
- Tuned LinearSVC test macro F1: 0.9231
- Gain on test: 2.84 points (in CV: 2.59 points)
- **Held: tuning improved test macro F1 by 2.84 points (predicted 2-3).**

## Classification reports (test set)

### Majority class: DummyClassifier(strategy='most_frequent')

```
              precision    recall  f1-score   support

negative (0)     0.0000    0.0000    0.0000      2153
positive (1)     0.7847    1.0000    0.8794      7847

    accuracy                         0.7847     10000
   macro avg     0.3923    0.5000    0.4397     10000
weighted avg     0.6158    0.7847    0.6900     10000
```

### TfidfVectorizer() + LogisticRegression(max_iter=1000)

```
              precision    recall  f1-score   support

negative (0)     0.8933    0.7506    0.8157      2153
positive (1)     0.9344    0.9754    0.9545      7847

    accuracy                         0.9270     10000
   macro avg     0.9139    0.8630    0.8851     10000
weighted avg     0.9256    0.9270    0.9246     10000
```

### TfidfVectorizer() + LinearSVC(random_state=42), defaults

```
              precision    recall  f1-score   support

negative (0)     0.8616    0.8068    0.8333      2153
positive (1)     0.9479    0.9644    0.9561      7847

    accuracy                         0.9305     10000
   macro avg     0.9048    0.8856    0.8947     10000
weighted avg     0.9293    0.9305    0.9297     10000
```

### Tuned vectorizer + LinearSVC (GridSearchCV best, refit on train.csv)

```
              precision    recall  f1-score   support

negative (0)     0.8721    0.8871    0.8796      2153
positive (1)     0.9689    0.9643    0.9666      7847

    accuracy                         0.9477     10000
   macro avg     0.9205    0.9257    0.9231     10000
weighted avg     0.9481    0.9477    0.9479     10000
```
