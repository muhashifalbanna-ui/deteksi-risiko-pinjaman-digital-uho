import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def train_and_evaluate(
    train_path="credit_risk_train_80.csv",
    test_path="credit_risk_test_20.csv",
    output_path="model_artifacts.joblib",
):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["loan_status"])
    y_train = train_df["loan_status"]
    X_test = test_df.drop(columns=["loan_status"])
    y_test = test_df["loan_status"]

    num_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]
    cat_cols = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = round(neg_count / pos_count, 2)

    xgb_pipeline = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.08,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    eval_metric="logloss",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    svm_pipeline = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                SVC(
                    C=1.5,
                    kernel="rbf",
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=42,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    xgb_cv = cross_validate(xgb_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    svm_cv = cross_validate(svm_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    xgb_pipeline.fit(X_train, y_train)
    svm_pipeline.fit(X_train, y_train)

    test_summary = {}
    for name, model in [("XGBoost", xgb_pipeline), ("SVM", svm_pipeline)]:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        test_summary[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm.tolist(),
        }

    cv_summary = {
        "XGBoost": {m: round(float(xgb_cv[f"test_{m}"].mean()), 4) for m in scoring},
        "SVM": {m: round(float(svm_cv[f"test_{m}"].mean()), 4) for m in scoring},
    }

    artifacts = {
        "xgb_model": xgb_pipeline,
        "svm_model": svm_pipeline,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cv_summary": cv_summary,
        "test_summary": test_summary,
        "dataset_info": {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "total_rows": len(train_df) + len(test_df),
        },
    }

    joblib.dump(artifacts, output_path, compress=3)
    return artifacts


if __name__ == "__main__":
    print("Melatih model XGBoost dan SVM (5-Fold CV + Evaluasi 80:20)...")
    res = train_and_evaluate()
    print("\n=== HASIL 5-FOLD CROSS VALIDATION ===")
    print(pd.DataFrame(res["cv_summary"]).T)
    print("\n=== HASIL EVALUASI DATA UJI (20%) ===")
    for model_name, metrics in res["test_summary"].items():
        print(f"\nModel: {model_name}")
        for k, v in metrics.items():
            if k != "confusion_matrix":
                print(f"  {k.upper()}: {v}")
        print(f"  Confusion Matrix: {metrics['confusion_matrix']}")
    print("\nModel berhasil disimpan ke model_artifacts.joblib")
