# 🚢 Titanic Survival Prediction

This project aims to **predict the survival of passengers on the Titanic** using various machine learning techniques such as **Logistic Regression** and **Random Forest Classifier**.

---

## 📘 Project Overview
The goal of this project is to build a **classification model** that predicts whether a passenger survived the Titanic disaster based on features like **age, sex, passenger class**, and more.

---

## 📊 Dataset

The project uses the standard **Titanic dataset** from Kaggle, which includes the following files:

- **`train.csv`** — Training data containing passenger information and the target variable `Survived`.
- **`test.csv`** — Test data containing similar passenger information but without the `Survived` column.

---

## 🧠 Methodology

### 1. Data Loading
Load the `train.csv` and `test.csv` datasets into pandas DataFrames.

### 2. Feature Engineering
Create new features from existing ones to enhance model performance:
- **Title** — Extracted from the `Name` field.
- **Rare Titles** — Grouped uncommon titles into a single category.
- **FamilySize** — Calculated as `SibSp + Parch + 1`.
- **IsAlone** — Binary indicator of whether a passenger is traveling alone.
- **FarePerPerson** — Derived as `Fare / FamilySize`.
- **HasCabin** — Indicates whether cabin information is available.
- **Deck** — Extracted as the first letter from the `Cabin` field.

### 3. Data Preprocessing
Data is prepared using a **scikit-learn pipeline**:
- **Numerical features:** Imputed with the median and scaled using `StandardScaler`.
- **Categorical features:** Imputed with the most frequent value and one-hot encoded using `OneHotEncoder`.

### 4. Model Selection
Two classification algorithms are used:
- **Logistic Regression**
- **Random Forest Classifier**

### 5. Training and Evaluation
- Split the training data into **training** and **validation** sets.
- Train **baseline** models and evaluate them using metrics like **Accuracy, Precision, Recall, F1-score**, and **ROC AUC**.
- Perform **hyperparameter tuning** using `GridSearchCV` with cross-validation to optimize model parameters.
- Evaluate the tuned models on the validation set.

### 6. Feature Importance
Feature importances are derived from the **Random Forest model** to identify which features contribute most to the predictions.

### 7. Prediction and Submission
- Use the best-performing model (Random Forest) to predict survival on the **test set**.
- Generate `submission.csv` in the required **Kaggle competition format**:
