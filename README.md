# Credit Risk Scoring — German Credit Data

Predicts whether a loan applicant will default, from 1,000 historical
consumer loan records. Two models are trained and compared: logistic
regression (the decision model — its coefficients read as a scorecard)
and a random forest (a check on whether a more flexible model does
materially better).

## Data

The dataset is the cleaned version of the UCI Statlog German Credit
data (Hofmann, University of Hamburg, 1994), 1,000 borrowers:

- Source: `data/german_credit_data.csv` (copy of the cleaned file hosted
  at https://huggingface.co/datasets/inGeniia/german-credit-risk_credit-scoring_mlp)
- Target: `Risk` — 700 good / 300 bad, so the default rate is 30%.
- Amounts are in Deutsche Marks (DM), the currency of the original data.

| Feature | Type | Notes |
| --- | --- | --- |
| Age | Numeric | 19–75 years |
| Sex | Categorical | male / female |
| Job | Numeric | 0–3, ordered skill scale (unskilled to highly qualified) |
| Housing | Categorical | own / rent / free |
| Saving accounts | Categorical | little / moderate / quite rich / rich |
| Checking account | Categorical | little / moderate / rich |
| Credit amount | Numeric | DM 250–18,424 |
| Duration | Numeric | 4–72 months |
| Purpose | Categorical | car, radio/TV, furniture/equipment, business, education, repairs, domestic appliances, vacation/others |

Missing values: `Saving accounts` is empty for 183 borrowers (18.3%)
and `Checking account` for 394 (39.4%). These are not dropped — in the
original data an empty field means the applicant has no account of that
type on record, so both are filled with the category `unknown` and the
models can use the absence of an account as information.

## Method

- Stratified 80/20 train/test split (`random_state=42`): 800 training,
  200 test rows (140 good, 60 default).
- Numeric features are standardised; categorical features are one-hot
  encoded. Both models use the same preprocessing.
- Both models use `class_weight="balanced"`. A missed default costs a
  lender more than a rejected good borrower, so recall on the default
  class is the metric that matters most here, and the classes are
  imbalanced (30% defaults).
- The decision threshold is 0.5 throughout: predicted probability above
  0.5 means "default".

## Results (test set, n = 200)

| Metric | Logistic regression | Random forest |
| --- | --- | --- |
| Accuracy | 0.715 | 0.715 |
| Precision (default) | 0.517 | 0.522 |
| Recall (default) | 0.750 | 0.600 |
| F1 (default) | 0.612 | 0.558 |
| ROC-AUC | 0.761 | 0.772 |

Confusion matrices (rows = actual, cols = predicted):

| | Logistic regression | | Random forest | |
| --- | --- | --- | --- | --- |
| Actual good | 98 | 42 flagged | 107 | 33 flagged |
| Actual default | 15 missed | 45 caught | 24 missed | 36 caught |

The two models are close on accuracy and AUC, but they are not
equivalent where it counts. Logistic regression catches 45 of the 60
defaults (recall 0.750) against the forest's 36 (recall 0.600), at the
cost of flagging 42 good borrowers instead of 33. For a lender, the
missed default is the expensive error, so logistic regression is the
model to use — and it has the advantage of being explainable.

![ROC curves](charts/roc_curve.png)
![Confusion matrices](charts/confusion_matrix.png)

## What drives default risk

Logistic regression coefficients, read as a scorecard. Positive means
the factor pushes the predicted risk up; negative pushes it down.
(Coefficients for the standardised numeric features are per standard
deviation.)

| Factor | Coefficient | What the data shows |
| --- | --- | --- |
| Checking account: no account on record | −1.01 | Default rate 11.7% (394 borrowers) |
| Purpose: education | +0.71 | Default rate 39.0% (59 borrowers) |
| Checking account: little | +0.65 | Default rate 49.3% (274 borrowers) |
| Saving accounts: rich | −0.61 | Default rate 12.5% (48 borrowers) |
| Purpose: repairs | +0.55 | Default rate 36.4% (22 borrowers) |
| Purpose: vacation/others | −0.53 | Only 12 borrowers — do not over-read this one |
| Saving accounts: little | +0.50 | Default rate 36.0% (603 borrowers) |
| Duration | +0.44 | Defaulters average 24.9 months vs 19.2 for good borrowers |
| Saving accounts: moderate | +0.43 | Default rate 33.0% (103 borrowers) |
| Purpose: radio/TV | −0.41 | Default rate 22.1% (280 borrowers) |
| Saving accounts: no account on record | −0.34 | Default rate 17.5% (183 borrowers) |
| Checking account: moderate | +0.32 | Default rate 39.0% (269 borrowers) |

The pattern is consistent across both models: account balances and
loan length carry the signal. A small or negative checking balance is
the single strongest warning sign (49.3% default rate), while a rich
savings balance (12.5%) and no checking account on record (11.7%) sit
at the other end. Defaulters also borrow more (average DM 3,938 vs
DM 2,986) and for longer (24.9 vs 19.2 months). The random forest
agrees on the ranking — its top features are credit amount (0.200),
age (0.158) and duration (0.146).

![Risk drivers](charts/drivers.png)

## Using the score

`scores.csv` holds the 200 test borrowers with their actual outcome,
the model's prediction and the predicted default probability. The
probability is the working output: a lender can set the cut-off where
it wants it instead of taking 0.5 as given. Lowering the cut-off
catches more defaults and rejects more good borrowers; raising it
does the reverse. The trade-off is visible in the ROC curve.

## How to run

```bash
pip install -r requirements.txt
python3 credit_risk_scoring.py
```

The script reads `data/german_credit_data.csv`, trains both models,
prints the metrics and writes the three charts to `charts/` and the
scored test set to `scores.csv`.

## Limitations

- The data is from 1994 Germany and has 1,000 rows — small and dated.
  It demonstrates the method; it is not a production scorecard.
- Accuracy is 0.715 and about half of the flagged borrowers are
  actually good, so this works as a screening tool, not as a sole
  decision-maker.
- The dataset records `Sex` as a feature. A real lender would need to
  check whether using it is lawful in its market before deploying
  anything like this.

## Files

```
credit-risk-scoring/
├── credit_risk_scoring.py   # the whole analysis, end to end
├── README.md
├── requirements.txt
├── data/
│   └── german_credit_data.csv
├── charts/
│   ├── roc_curve.png
│   ├── drivers.png
│   └── confusion_matrix.png
└── scores.csv               # test set with predictions and probabilities
```
