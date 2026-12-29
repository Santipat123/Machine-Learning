# ML-03-EEG-Classification

EEG Behavior Classification is a Python project that uses a Decision Tree to classify EEG signals into behavioral/mental classes. It follows the `ML-03-Classification` pipeline: loading via `kagglehub`, EDA plots, preprocessing, baseline training, `GridSearchCV` tuning, and testing with outputs saved to `result_csv/` and `result_plot/`.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [Kaggle EEG Dataset (samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) via `kagglehub` |
| Preprocessing | Numeric EEG feature selection, median imputation, `LabelEncoder` |
| Train / Test | 80 / 20, stratified, `random_state=42` |
| Algorithm | `DecisionTreeClassifier`, `random_state=42` |
| Models | Baseline (default parameters) and Tuned (`GridSearchCV`) |
| Tuning | `GridSearchCV`, 5-fold stratified CV, scoring = `accuracy` |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix |

### Classification Performance

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, baseline | - | - | - | - | - | - |
| Decision Tree, tuned | - | - | - | - | - | - |

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion matrix of the tuned model"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Feature importance of the tuned model"></td>
  </tr>
</table>

### Fine-Tuning Decision Tree Parameters

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Baseline vs tuned model"></td>
  </tr>
</table>

## Run

```powershell
$py = "C:\Users\Santipat\AppData\Local\Programs\Python\Python311\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py .\run_proj.py
```

## Summary
- Fill in actual metrics from `result_csv/06_model_comparison.csv` and `result_csv/06_per_class_tuned.csv`.
- Note overfitting, class imbalance, and potential subject-wise leakage.
