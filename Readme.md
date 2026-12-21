# Week 03 – Supervised Prediction Comparison

## 1. Project Overview

This project implements supervised machine learning using classification and regression algorithms as part of the Sheet 5 – Mini-Lab & Weekly Deliverable.

The project demonstrates how different machine learning models learn from data, make predictions, and are evaluated using suitable performance metrics.

Two tasks are implemented:

- **Classification:** Predicting wine categories using the built-in Wine dataset.
- **Regression:** Predicting numeric exam scores using a synthetic dataset.

## 2. Project Structure

```text
Week-03/
│
├── requirements.txt
├── dataset.csv
├── classification.py
├── regression.py
│
├── Walkthrough/
│   ├── classification_regression.py
│   ├── linear_regression_prediction.py
│   └── README.md
│
└── Outputs/
    ├── classification_results.txt
    ├── regression_results.txt
    ├── regression_comparison.png
    └── environment_versions.txt
```

## 3. Classification

### Dataset

- Dataset: Built-in Wine dataset from Scikit-learn.
- Total samples: 178.
- Features: 13 numeric chemical measurements.
- Target: Wine class.
- Number of classes: 3.

### Algorithms Used

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)

StandardScaler is included inside each machine learning pipeline to scale the features.

### Model Selection

The dataset is divided into development and held-out test sets. The development data is further divided into training and validation sets.

The models are compared using validation accuracy. The selected model is then evaluated on the held-out test set.

### Recorded Validation Results

| Algorithm           | Validation Accuracy |
| ------------------- | ------------------: |
| Logistic Regression |              0.9706 |
| KNN (k=5)           |              0.9706 |
| SVM (RBF)           |              0.9706 |

**Selected model:** Logistic Regression.

**Held-out test accuracy:** 1.0000 (100%).

### Observation

All three classifiers achieved the same validation accuracy. Logistic Regression was selected because it appeared first in the model list. The selected model correctly classified all 45 held-out test samples in this recorded run.

## 4. Regression

### Dataset

- Dataset: Self-created synthetic numeric dataset.
- Number of rows: 20.
- Input feature: `study_hours`.
- Target variable: `exam_score`.

The dataset represents a fictional relationship between study hours and examination scores.

### Algorithms Used

1. Dummy Regressor
2. Linear Regression
3. Polynomial Regression (degree 2)

All three models are evaluated using the same training and validation split.

### Recorded Validation Results

| Algorithm             |    MAE |   RMSE |     R² |
| --------------------- | -----: | -----: | -----: |
| Dummy Regressor       | 12.860 | 13.886 | -0.001 |
| Linear Regression     |  1.303 |  1.485 |  0.989 |
| Polynomial Regression |  0.316 |  0.376 |  0.999 |

**Selected model:** Polynomial Regression (degree 2).

### Held-out Test Results

- MAE: 0.550
- RMSE: 0.675
- R²: 0.998

### Observation

Polynomial Regression achieved the lowest validation error because the synthetic dataset represents a curved relationship. It performed better than the linear model on this particular dataset.

## 5. Classification vs Regression

| Classification                                       | Regression                        |
| ---------------------------------------------------- | --------------------------------- |
| Predicts a category or class.                        | Predicts a numeric value.         |
| Output is categorical.                               | Output is continuous or numeric.  |
| Example: Wine class prediction.                      | Example: Exam score prediction.   |
| Evaluated using accuracy and classification metrics. | Evaluated using MAE, RMSE and R². |

## 6. Technologies and Dependencies

- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 7. How to Run the Project

Open the terminal in the main project folder.

Run the classification program:

```bash
python classification.py
```

Run the regression program:

```bash
python regression.py
```

The generated results and comparison plot are stored in the `Outputs` folder.

## 8. Walkthrough Reproduction

The `Walkthrough` folder contains separate reproductions of the Sheet 3 Hands-On Code Walkthrough examples.

It includes:

- `classification_regression.py`
- `linear_regression_prediction.py`

Refer to `Walkthrough/README.md` for execution instructions.

## 9. Output Files

The `Outputs` folder contains:

- `classification_results.txt` – classification validation and test results.
- `regression_results.txt` – regression evaluation results.
- `regression_comparison.png` – regression model comparison plot.
- `environment_versions.txt` – Python and library version information.





