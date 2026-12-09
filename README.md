# Loan Approval Prediction

A Jupyter notebook exploring classification models for predicting whether a loan application is approved (`Y`) or rejected (`N`).

## Project files

- `index.ipynb` — data exploration, preprocessing, model training, evaluation, and tuning.
- `data.csv` — loan application dataset.

## Workflow

1. Load and explore the dataset, including missing values and a few feature plots.
2. Drop rows with missing values, leaving **505 of 598 rows**.
3. One-hot encode the features with `pandas.get_dummies`.
4. Split the data into training and test sets with an 80/20 split and `random_state=42` (**101 test rows**).
5. Train and compare decision trees, random forest, logistic regression, and SVM models.
6. Use Bayesian optimization to tune logistic regression and random forest.

## Test-set results

All accuracies below are from the notebook's same held-out test split. The test set contains **25 rejected (`N`)** and **76 approved (`Y`)** applications.

| Model | Test accuracy | Recall: N | Recall: Y | Weighted F1 |
|---|---:|---:|---:|---:|
| Decision Tree (`max_depth=1`) | **89.11%** | 0.56 | 1.00 | 0.88 |
| Decision Tree (`max_depth=3`) | 87.13% | 0.52 | 0.99 | 0.86 |
| Decision Tree (`splitter=random`, `max_depth=2`) | **89.11%** | 0.56 | 1.00 | 0.88 |
| Random Forest (`100` trees, `max_depth=2`) | **89.11%** | 0.56 | 1.00 | 0.88 |
| Logistic Regression (`max_iter=800`) | **89.11%** | 0.56 | 1.00 | 0.88 |
| SVM (linear) | 82.18% | 0.44 | 0.95 | 0.81 |
| SVM (RBF) | 75.25% | 0.00 | 1.00 | 0.65 |
| SVM (polynomial, `degree=10`) | 74.26% | 0.04 | 0.97 | 0.66 |
| Bayesian-tuned Logistic Regression (unscaled) | 88.12% | 0.60 | 0.97 | 0.87 |
| Bayesian-tuned Logistic Regression (scaled pipeline) | 88.12% | 0.60 | 0.97 | 0.87 |
| Bayesian-tuned Random Forest | 88.12% | 0.56 | 0.99 | 0.87 |

The highest observed test accuracy is **89.11%**, shared by four baseline models. The tuned Random Forest scored **88.12%** on this split, so it did not beat the baseline test accuracy in this run.

### Confusion matrices

Rows are actual labels and columns are predicted labels, in `[N, Y]` order:

| Model | Confusion matrix `[[TN, FP], [FN, TP]]` |
|---|---|
| Decision Tree (`max_depth=1`) | `[[14, 11], [0, 76]]` |
| Decision Tree (`max_depth=3`) | `[[13, 12], [1, 75]]` |
| Decision Tree (`splitter=random`, `max_depth=2`) | `[[14, 11], [0, 76]]` |
| Random Forest (baseline) | `[[14, 11], [0, 76]]` |
| Logistic Regression (baseline) | `[[14, 11], [0, 76]]` |
| SVM (linear) | `[[11, 14], [4, 72]]` |
| SVM (RBF) | `[[0, 25], [0, 76]]` |
| SVM (polynomial) | `[[1, 24], [2, 74]]` |
| Logistic Regression (Bayesian-tuned, unscaled) | `[[15, 10], [2, 74]]` |
| Logistic Regression (Bayesian-tuned, scaled) | `[[15, 10], [2, 74]]` |
| Random Forest (Bayesian-tuned) | `[[14, 11], [1, 75]]` |

### Bayesian optimization

| Model | Best parameters recorded | Best cross-validation score | Test accuracy |
|---|---|---:|---:|
| Logistic Regression (unscaled) | `C=3.479`, `penalty=l1`, `solver=liblinear` | 79.70% accuracy | 88.12% |
| Logistic Regression (scaled) | `C=15.379`, `penalty=l2`, `solver=liblinear` | 68.62% balanced accuracy | 88.12% |
| Random Forest | `600` trees, `max_depth=5`, `max_features=sqrt`, `min_samples_leaf=1`, `min_samples_split=2`, `class_weight=None` | 79.21% accuracy | 88.12% |

The scaled Logistic Regression search optimizes **balanced accuracy**, while the other listed searches use **accuracy**; their cross-validation scores are therefore not directly comparable.

## Notes and limitations

- The test set is majority-approved: 76 `Y` versus 25 `N`. Accuracy alone can hide poor performance on rejected applications; for example, the RBF SVM predicted every test example as approved. Compare per-class recall, precision, F1, and confusion matrices too.
- The notebook one-hot encodes `Loan_ID` along with the other features. Since it is an identifier rather than an application characteristic, consider dropping it and re-running the evaluation.
- Dropping every row with a missing value removes 93 records. Imputation may retain more data, but should be fitted within the training workflow.
- The baseline Logistic Regression reached its `max_iter=800` limit and emitted a convergence warning. The notebook later tests a scaled pipeline.
- SVM models were evaluated on the unscaled features; SVMs are sensitive to feature scale.
- Repeatedly choosing models based on the same test split can make its score optimistic. Use cross-validation for model selection and reserve an untouched test set for final evaluation.
- These are educational model-comparison results, not a basis for making real lending decisions.

## Run the notebook

Install the libraries used by the notebook, then open it in Jupyter:

```bash
python -m pip install pandas numpy matplotlib scikit-learn scikit-optimize jupyter
jupyter notebook
```

Run `index.ipynb` from top to bottom with `data.csv` in the project directory.
