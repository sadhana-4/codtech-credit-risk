# Task 2 · Credit Risk Assessment

Reference copy of the original CodTech project prepared with AI assistance. Third-party sources and their terms remain credited below.
- **Name:** SADHANA BM
- **Intern ID:** CIS817
- **Internship duration:** `4 weeks`
- **Project name:** Credit Risk Assessment
**CodTech Data Science Internship**

A small machine-learning project that estimates whether a historical credit-card account would miss its next payment. The app lets you change four inputs on a fictional account and compare a logistic regression model with a simple baseline. **Educational use only. Never use this model for lending decisions.**

## Run on Windows
Install Python 3.11 or 3.12 if needed. Open Command Prompt in this folder:

```bat
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

If the browser does not open automatically, use http://localhost:8501. Select **Two-month delay example** from the menu and then open **See held-out evaluation**. The CSV is included; no account or API key is needed. If the app cannot be opened, run the same training and evaluation in the terminal:

```bat
.venv\Scripts\python model.py
.venv\Scripts\python -m unittest -v
```

On macOS/Linux, use `python3 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python`.

## Method
1. Keep four financial values: credit limit, latest recorded repayment status, latest bill, and latest payment. Leave out ID, age, sex, marital status and education; this does **not** ensure fairness.
2. Split 30,000 records into an 80% training set and a 20% test set. Stratification preserves the class proportions, and a fixed seed lets you reproduce the split.
3. Learn standardization from training data only and fit logistic regression. Compare against a majority baseline that always says “no default.”
4. Score the unseen test rows. Accuracy and default recall use a 0.50 threshold; ROC-AUC and average precision measure ranking across thresholds.

### Observed results (6,000 held-out records)
| Model | Accuracy | ROC-AUC | Average precision | Default recall |
|:--|--:|--:|--:|--:|
| Majority baseline | 77.9% | 0.500 | 0.221 | 0.0% |
| Logistic regression | 81.1% | 0.698 | 0.482 | 25.6% |

The model identified 340 of the 1,327 defaults at the 0.50 threshold. It missed 987 defaults, even though accuracy exceeded 80%. That's why accuracy alone is misleading here. The two fictional examples return about **9.8%** and **56.7%**. These are model scores, not validated predictions for real applicants.

## Source and limitations
I-Cheng Yeh (2009), [Default of Credit Card Clients](https://doi.org/10.24432/C55S3H), UCI Machine Learning Repository. Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The bundled `data/credit.csv` is adapted from the [official XLS file](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): it retains only four financial columns and the target, renames the target, and converts the sheet to CSV; all 30,000 rows are preserved. Data comes from historical Taiwanese credit-card accounts, with repayment records April to September 2005. Monetary amounts are NT dollars. A positive repayment code is the recorded delay in months, with 9 meaning nine months or more. The source explicitly defines −1 as “pay duly”; other non-positive source codes are retained without assuming that they mean exactly the same thing.

One historical cohort cannot establish how the model will work for a different population or period. The model has no external validation or fairness audit and was not calibrated for practical deployment. Financial inputs can still reflect inequalities even without direct demographic variables.

## Quick viva
- **What does the model predict?** The dataset's binary label for credit card default in the following month.
- **Why use logistic regression?** It's an interpretable baseline for binary classification and produces a score from 0 to 1.
- **Why split before scaling?** Otherwise the scaler learns from held-out data and gives an overly optimistic evaluation.
- **Why not rely on accuracy?** Most records did not default. A model that never predicts default already scores 77.9% accuracy but misses every default.
- **What would you improve next?** Compare thresholds on a separate validation set, check calibration, and test on more recent data.


## Output evidence

See [outputs/](outputs/) for captures and visual results. Run the project yourself and make sure you can explain the output before submitting.

![Output from running the demo](outputs/sample-result.png)

[View the held-out confusion matrix chart](outputs/confusion-matrix.svg).
