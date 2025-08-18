# train_model.py
import sys
import os
import joblib
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from automate_preprocessing import preprocess_diabetes_data

# Inisialisasi MLflow
mlflow.set_experiment("diabetes_predictionV3")

# Autolog mlflow
mlflow.sklearn.autolog()

# Load dan preprocessing data langsung dari fungsi
X_train, X_test, y_train, y_test, scaler = preprocess_diabetes_data("dataset/diabetes_preprocessed.csv")

# Mulai MLflow logging
with mlflow.start_run():

    # Logging parameter
    model = LogisticRegression(max_iter=1000)
    # Train model
    model.fit(X_train, y_train)

    # Infer signature
    signature = infer_signature(X_train, model.predict(X_train))  
    input_example = X_train[0:1]

    # Predict
    y_pred = model.predict(X_test)

    # Evaluasi
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("Model telah dilatih dan dicatat di MLflow.")

filename = 'model.pkl'
joblib.dump(model, filename)