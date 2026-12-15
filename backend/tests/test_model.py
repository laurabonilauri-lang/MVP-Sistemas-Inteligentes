from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

DATASET_URL = (
    "https://raw.githubusercontent.com/laurabonilauri-lang/"
    "MVP-Sistemas-Inteligentes/main/dataset/Telco-Customer-Churn.csv"
)
MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "app"
    / "model"
    / "telco_churn_pipeline.joblib"
)

MIN_ACCURACY = 0.72
MIN_F1_SCORE = 0.60
MIN_RECALL = 0.70


def _load_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """Carrega o dataset e recria o conjunto de teste estratificado."""
    df = pd.read_csv(DATASET_URL)
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    y = df["Churn"].map({"No": 0, "Yes": 1})
    X = df.drop(columns=["Churn"])

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    return X_test, y_test


def test_model_meets_performance_thresholds():
    """Garante que o modelo exportado atenda aos limiares mínimos exigidos."""
    assert MODEL_PATH.exists(), f"Arquivo do modelo não encontrado em: {MODEL_PATH}"

    pipeline = joblib.load(MODEL_PATH)
    X_test, y_test = _load_test_split()
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)

    assert acc >= MIN_ACCURACY, (
        f"Accuracy ({acc:.4f}) abaixo do threshold mínimo ({MIN_ACCURACY:.4f})"
    )
    assert f1 >= MIN_F1_SCORE, (
        f"F1-Score ({f1:.4f}) abaixo do threshold mínimo ({MIN_F1_SCORE:.4f})"
    )
    assert rec >= MIN_RECALL, (
        f"Recall ({rec:.4f}) abaixo do threshold mínimo ({MIN_RECALL:.4f})"
    )