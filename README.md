Titanic Survival Prediction
This project aims to predict the survival of passengers on the Titanic using various machine learning techniques.

Project Overview
The goal is to build a classification model that predicts whether a passenger survived the Titanic disaster based on features like age, sex, passenger class, and more.

Data
The project uses the standard Titanic dataset, which includes train.csv and test.csv.

train.csv: Contains the training data with passenger information and the Survived target variable.
test.csv: Contains the test data with similar passenger information but without the Survived target variable.
Methodology
The approach involves the following steps:

Data Loading: Load the train.csv and test.csv datasets into pandas DataFrames.
Feature Engineering: Create new features from existing ones to improve model performance. This includes:
Extracting titles from names (Title).
Grouping rare titles.
Calculating family size (FamilySize) from SibSp and Parch.
Creating a binary feature indicating if a passenger is alone (IsAlone).
Calculating fare per person (FarePerPerson).
Creating a binary feature indicating if cabin information is available (HasCabin).
Extracting the deck from the cabin information (Deck).
Data Preprocessing: Prepare the data for machine learning models using a scikit-learn pipeline:
Numerical features are imputed with the median and scaled using StandardScaler.
Categorical features are imputed with the most frequent value and one-hot encoded using OneHotEncoder.
Model Selection: Two classification models are used:
Logistic Regression
Random Forest Classifier
Training and Evaluation:
The training data is split into training and validation sets.
Baseline models are trained and evaluated.
Hyperparameter tuning is performed using GridSearchCV with cross-validation to find the best parameters for each model based on ROC AUC score.
The tuned models are evaluated on the validation set.
Feature Importance: Feature importance is calculated for the Random Forest model to understand which features contribute most to the predictions.
Prediction and Submission: Predictions are made on the test set using the best performing model (Random Forest in this case), and a submission.csv file is generated in the format required for the Kaggle competition.
Model Saving: The trained best models are saved to disk using joblib.
Results
The notebook provides evaluation metrics for both baseline and tuned models, including Accuracy, Precision, Recall, F1-score, and ROC AUC. Feature importances for the Random Forest model are also displayed and visualized.

(You can include specific metrics from your run here if you like)

Files
train.csv: Training data (assumed to be in the same directory).
test.csv: Test data (assumed to be in the same directory).
Titanic_survival_pipeline.py: The Python script containing the code for the entire pipeline.
submission.csv: The generated submission file with predictions on the test set.
best_logreg.pkl: Saved Logistic Regression model.
best_rf.pkl: Saved Random Forest model.
Requirements
The following Python libraries are required:

pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
You can install them using pip:
