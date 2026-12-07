# Risk Alert Classifier

A machine learning project to identify high-risk customers in digital banking. The dataset contains 4,600 records and 19 columns. Risk status 0 means low risk and 1 means high risk.

## Project workflow

- Data preparation: stratified 80:20 split, categorical encoding, scaling and KNN imputation.
- Baseline: Logistic Regression.
- Imbalance handling: random under-sampling, random over-sampling, SMOTE and ADASYN.
- Tree models: Decision Tree and Random Forest.
- Hyperparameter tuning: RandomizedSearchCV and GridSearchCV.
- Evaluation: accuracy, precision, recall, F1, ROC-AUC and confusion matrix.

## Results

| Model | Accuracy | Recall | F1 | AUC | False negatives |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| Over Sampling | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| SMOTE | 0.9989 | 1.0000 | 0.9955 | 1.0000 | 0 |
| ADASYN | 0.9978 | 1.0000 | 0.9911 | 1.0000 | 0 |
| Under Sampling | 0.9967 | 1.0000 | 0.9867 | 1.0000 | 0 |
| Grid Search | 0.9978 | 0.9820 | 0.9909 | 1.0000 | 2 |
| Tuned Random Forest | 0.9967 | 0.9730 | 0.9863 | 1.0000 | 3 |
| Random Forest | 0.9957 | 0.9640 | 0.9817 | 0.9998 | 4 |
| Tuned Decision Tree | 0.9772 | 0.9369 | 0.9083 | 0.9925 | 7 |
| Decision Tree | 0.9783 | 0.9009 | 0.9091 | 0.9449 | 11 |

Logistic Regression was saved as the final model. It tied with random over-sampling, achieving 100% on the recorded test metrics with zero false negatives. These unusually high results should be checked for leakage and validated on independent data; the test set was also used for model selection. This is an educational project, not a production banking system.

## Screenshots

The following plots are extracted from the executed project notebook.

### Class distribution
![Class distribution](screenshots/class_distribution.png)

### Sampling comparison
![Sampling comparison](screenshots/sampling_comparison.png)

### ROC curves
![ROC curves](screenshots/roc_curves.png)

### Final confusion matrix
![Final confusion matrix](screenshots/final_confusion_matrix.png)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Enter customer details and click Predict Risk. Keep the saved model, scaler, imputer and feature columns in the same folder as app.py.

## Live app 

- Live Streamlit URL: [add after deployment](https://risk-alert-classifier-subhash.streamlit.app/).

## Conclusion

Recall and false negatives are important for identifying risky customers. Sampling and tuning should be compared using multiple metrics, and the selected model should be independently validated before real-world use.
