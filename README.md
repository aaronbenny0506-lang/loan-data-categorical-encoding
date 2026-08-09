# Loan Dataset Preprocessing

This repository contains a Pandas-only preprocessing pipeline that converts
the categorical columns in a loan-application dataset (`loan.csv`) into
numerical form, suitable for machine learning models.

## Repository Structure

```
loan-preprocessing/
├── data/
│   ├── loan.csv            # Original raw dataset
│   └── loan_cleaned.csv    # Cleaned, fully numeric dataset (output)
├── src/
│   └── preprocess.py       # Preprocessing script
└── README.md
```

## Dataset

`loan.csv` contains 45,015 rows and 12 columns describing loan applicants,
including demographic info, loan details, and the loan outcome
(`loan_status`).

## Steps Performed

1. **Load the dataset** with `pandas.read_csv`.
2. **Identify categorical columns** using `df.select_dtypes(include=["object", "str"])`.
   Four categorical columns were found:
   - `loan_intent`
   - `person_education`
   - `person_home_ownership`
   - `previous_loan_defaults_on_file`
3. **Handle missing values**: a small number of rows (5 out of 45,015)
   contained nulls in numeric fields; these rows were dropped.
4. **Encode categorical columns**, choosing the technique that fits each
   column's nature:

   | Column | Type | Encoding Technique | Reasoning |
   |---|---|---|---|
   | `previous_loan_defaults_on_file` | Binary (Yes/No) | Manual 0/1 mapping | Only two categories — one column is enough. |
   | `person_education` | Ordinal (High School → Doctorate) | Ordinal integer mapping (0–4) | Education levels have a natural order; preserving it keeps the ranking meaningful for the model. |
   | `loan_intent` | Nominal (6 categories) | One-hot encoding (`pd.get_dummies`) | No inherent order between intents, so dummy variables avoid implying a false ranking. |
   | `person_home_ownership` | Nominal (4 categories) | One-hot encoding (`pd.get_dummies`) | Same reasoning as above. |

   All encoding is done with **Pandas only** (`.map()` for binary/ordinal
   columns, `pd.get_dummies()` for nominal columns) — no scikit-learn or
   other libraries are used.

5. **Save the cleaned dataset** to `data/loan_cleaned.csv`. The final
   dataset has 45,010 rows and 20 fully numeric columns.

## How to Run

```bash
pip install pandas
python src/preprocess.py --input data/loan.csv --output data/loan_cleaned.csv
```

Optional arguments:
- `--input`: path to the raw CSV (default `data/loan.csv`)
- `--output`: path to save the cleaned CSV (default `data/loan_cleaned.csv`)

## Reference

- [How to Deal with Categorical Data in Machine Learning – KDnuggets](https://www.kdnuggets.com/2021/05/deal-with-categorical-data-machine-learning.html)
