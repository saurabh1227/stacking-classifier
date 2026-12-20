# Ensemble Learning: AdaBoost & Stacking Classifier

A beginner-friendly Jupyter notebook that explains and implements two popular **ensemble learning** techniques with `scikit-learn`:

- **AdaBoost** (Adaptive Boosting): a boosting method that trains weak learners sequentially and focuses on previously misclassified samples.
- **Stacking** (Stacked Generalization): combines predictions of different models using a trained meta-model.

## What's inside

| Section | Description |
|---|---|
| Data loading & split | Loads `fruits.csv` (`sphericity`, `weight`, `label`) and creates a train/test split |
| Baselines | Decision Tree, Decision Stump and KNN as single-model reference |
| AdaBoost | Theory, `AdaBoostClassifier` with decision stumps, estimator weights, accuracy vs. number of estimators, confusion matrix |
| Stacking | Theory, `StackingClassifier` with 4 base models (2x Decision Tree, 2x KNN), different meta-models (Logistic Regression, Decision Tree, KNN), shallow-tree variant, meta-features |
| Comparison | Train/test accuracy table, 5-fold cross-validation, box plot |
| Decision boundaries | Visual comparison of Decision Tree, AdaBoost and Stacking |
| Conclusion | AdaBoost vs. Stacking summary and key takeaways |

## Concepts in short

### AdaBoost
1. Give every training sample an equal weight.
2. Train a weak learner (usually a depth-1 tree) and increase the weights of the samples it got wrong.
3. Repeat for `n_estimators` rounds; each learner gets a weight (`alpha`) based on its accuracy.
4. Final prediction = weighted vote of all weak learners.

Good for data that a single boundary cannot separate. Sensitive to noise and outliers.

### Stacking
1. **Level 0:** train different base models (e.g. Decision Tree, KNN, SVM).
2. Generate **out-of-fold predictions** with k-fold cross-validation to avoid data leakage.
3. **Level 1:** train a meta-model (default: Logistic Regression) on those predictions.
4. For new data, base models predict first, then the meta-model gives the final output.

### AdaBoost vs. Stacking

| | AdaBoost | Stacking |
|---|---|---|
| Type | Boosting (sequential) | Heterogeneous models + meta-model |
| Base learners | Same weak learner (stumps) | Different algorithms |
| Combination | Weighted vote | Trained meta-model |
| Main idea | Focus on hard samples | Learn how much to trust each model |

## Dataset

The notebook uses a small `fruits.csv` file with these columns:

| Column | Description |
|---|---|
| `sphericity` | How round the fruit is |
| `weight` | Weight of the fruit |
| `label` | Target class (binary) |

Place the file in the project root or inside a `data/` folder. If the file is missing, the notebook automatically generates a small **synthetic** dataset with the same columns, so it can still be run end-to-end.

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook ensemble_adaboost_stacking.ipynb
```

## Project structure

```
.
├── ensemble_adaboost_stacking.ipynb
├── README.md
├── requirements.txt
└── data/
    └── fruits.csv        # add your dataset here
```

## Tech stack

Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Jupyter

## Key learnings

- Ensembles often beat single models, but on very small datasets the test score can vary a lot, so use cross-validation.
- In stacking, the choice of meta-model matters; Logistic Regression is a safe default.
- Limiting the depth of base trees gives smoother probabilities.
- Scale features (`StandardScaler`) when using distance-based models like KNN on features with different ranges.

## References

- [scikit-learn: AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html)
- [scikit-learn: StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- [scikit-learn User Guide: Ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)

## Author

**Your Name**: [GitHub](https://github.com/<your-username>) | [LinkedIn](https://www.linkedin.com/in/<your-profile>)
