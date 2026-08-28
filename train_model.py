import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import utils

def main():
    print("Starting Model Training Pipeline...")

    dataset_path = 'dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found.")
        return

    df = utils.load_data(dataset_path)
    print(f"Dataset loaded successfully with shape: {df.shape}")

    df = utils.clean_data(df)

    target = 'Loan_Status'
    if target not in df.columns:
        print(f"Error: Target column '{target}' not found.")
        return

    X = df.drop(columns=[target])
    y = df[target]

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    print(f"Numerical columns: {num_cols}")
    print(f"Categorical columns: {cat_cols}")

    X, impute_values = utils.impute_missing_values(X, num_cols, cat_cols)

    X, encoders = utils.encode_features(X, cat_cols)

    X, scaler = utils.scale_features(X, num_cols)

    for col in num_cols:
        X[col] = X[col].astype(float)
    for col in cat_cols:
        X[col] = X[col].astype(int)

    feature_columns = X.columns.tolist()

    target_encoder = utils.LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    results = []
    best_model = None
    best_acc = 0
    best_model_name = ""

    print("\n--- Model Evaluation ---")
    for name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_proba)
        except Exception:
            roc_auc = np.nan

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4)
        })

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_model_name = name

    results_df = pd.DataFrame(results)
    print("\nModel Comparison Table:")
    print(results_df.to_string(index=False))

    print(f"\nBest Model Selected: {best_model_name} with Accuracy: {best_acc:.4f}")

    utils.save_artifact(best_model, "loan_prediction_model.pkl")
    utils.save_artifact(scaler, "scaler.pkl")

    encoders_dict = {
        "label_encoders": encoders,
        "impute_values": impute_values,
        "target_encoder": target_encoder,
        "num_cols": num_cols,
        "cat_cols": cat_cols
    }
    utils.save_artifact(encoders_dict, "encoders.pkl")
    utils.save_artifact(feature_columns, "feature_columns.pkl")

    print("\nArtifacts saved successfully:")
    print("- loan_prediction_model.pkl")
    print("- scaler.pkl")
    print("- encoders.pkl")
    print("- feature_columns.pkl")
    print("Training Pipeline Complete!")

if __name__ == "__main__":
    main()
