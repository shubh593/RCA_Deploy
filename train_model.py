from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
FEATURE_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please place Customer-Churn.csv in the project root directory."
        )

    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])

    X = df[FEATURE_COLUMNS]
    y = df["Churn"]
    return X, y


def main() -> None:
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest (Tuned)": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }

    print("Model Comparison:")
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"  - {name}: {acc:.4f}")

    # Selected model from the notebook
    selected_model = models["Random Forest (Tuned)"]
    joblib.dump(selected_model, MODEL_PATH)
    print(f"\nSaved selected model (Random Forest (Tuned)) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
