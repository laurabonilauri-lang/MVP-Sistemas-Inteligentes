from pathlib import Path
import joblib
from flask import Flask, jsonify, render_template, request
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "telco_churn_pipeline.joblib"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

app = Flask(__name__, template_folder=str(FRONTEND_DIR))

app = Flask(__name__, template_folder="templates")

model_pipeline = joblib.load(MODEL_PATH)

EXPECTED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def build_input_dataframe(payload: dict) -> pd.DataFrame:
    """Valida e monta o DataFrame de entrada no formato esperado pelo pipeline."""
    missing = [col for col in EXPECTED_COLUMNS if col not in payload]
    if missing:
        raise ValueError(f"Campos obrigatórios ausentes: {', '.join(missing)}")

    row = {
        "gender": str(payload["gender"]).strip(),
        "SeniorCitizen": int(payload["SeniorCitizen"]),
        "Partner": str(payload["Partner"]).strip(),
        "Dependents": str(payload["Dependents"]).strip(),
        "tenure": int(payload["tenure"]),
        "PhoneService": str(payload["PhoneService"]).strip(),
        "MultipleLines": str(payload["MultipleLines"]).strip(),
        "InternetService": str(payload["InternetService"]).strip(),
        "OnlineSecurity": str(payload["OnlineSecurity"]).strip(),
        "OnlineBackup": str(payload["OnlineBackup"]).strip(),
        "DeviceProtection": str(payload["DeviceProtection"]).strip(),
        "TechSupport": str(payload["TechSupport"]).strip(),
        "StreamingTV": str(payload["StreamingTV"]).strip(),
        "StreamingMovies": str(payload["StreamingMovies"]).strip(),
        "Contract": str(payload["Contract"]).strip(),
        "PaperlessBilling": str(payload["PaperlessBilling"]).strip(),
        "PaymentMethod": str(payload["PaymentMethod"]).strip(),
        "MonthlyCharges": float(payload["MonthlyCharges"]),
        "TotalCharges": float(payload["TotalCharges"]),
    }
    return pd.DataFrame([row], columns=EXPECTED_COLUMNS)


@app.route("/", methods=["GET"])
def index():
    """Renderiza a página inicial com o formulário de predição."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Executa a predição de churn a partir dos dados enviados pelo front-end."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Payload JSON inválido."}), 400

    try:
        input_df = build_input_dataframe(data)
        prediction_code = int(model_pipeline.predict(input_df)[0])
        churn_label = "Yes" if prediction_code == 1 else "No"
        message = (
            "Cliente com maior propensão a churn (Yes)"
            if prediction_code == 1
            else "Cliente sem propensão a churn (No)"
        )
        return jsonify(
            {
                "prediction": prediction_code,
                "churn": churn_label,
                "message": message,
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Erro interno ao processar a predição."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
