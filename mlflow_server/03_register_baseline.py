import os
import json
import yaml
import joblib
import tempfile
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import boto3
from botocore.client import Config


# ============================================================
# ОПИСАНИЕ (что делает скрипт)
# ============================================================
# 1 Читаем params.yaml (/home/mle-user/mle-project-sprint-2-final-project/params.yaml)
# 2 Скачиваем из S3: model.joblib, cv_res.json, X_train/X_test/y_train/y_test
# 3 Считаем предсказания на X_test и тестовые метрики (MAE/RMSE/R2)
# 4 Логируем в MLflow: параметры (params.yaml), метрики (MAE/RMSE/R2/CV + тестовые), артефакты (модель, cv_res.json, сплит, params.yaml, requirements.txt)
# 5 Логируем и регистрируем модель в MLflow Model Registry
#   (сигнатура выводится автоматически из input_example)

# ============================================================
# 0. КОНФИГ
# ============================================================
PARAMS_PATH = "/home/mle-user/mle-project-sprint-2-final-project/params.yaml"
REQUIREMENTS_PATH = "/home/mle-user/mle-project-sprint-2-final-project/requirements.txt"

with open(PARAMS_PATH, "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "real_estate_price_16")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "real_estate_linear_regression_16")

# S3
S3_ENDPOINT = os.getenv("MLFLOW_S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_BUCKET = os.getenv("S3_BUCKET_NAME")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

S3_ROOT = "mle-project-sprint-2-final-project"
S3_DATA_PREFIX = f"{S3_ROOT}/data/"
S3_MODELS_PREFIX = f"{S3_ROOT}/models/"
S3_METRICS_PREFIX = f"{S3_ROOT}/metrics/"
S3_MODEL_KEY = f"{S3_MODELS_PREFIX}model.joblib"
S3_METRICS_KEY = f"{S3_METRICS_PREFIX}cv_res.json"


# ============================================================
# 1. S3-КЛИЕНТ И СКАЧИВАНИЕ
# ============================================================
def make_s3_client():
    if not all([AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET]):
        raise RuntimeError("S3-переменные не заданы (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / S3_BUCKET_NAME)")
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(signature_version="s3v4"),
        region_name="ru-central1",
    )


def download(s3, key: str, local_path: Path):
    print(f"⬇️ Скачиваем: s3://{S3_BUCKET}/{key}")
    s3.download_file(S3_BUCKET, key, str(local_path))
    print(f"   ✅ Сохранено локально: {local_path}")


def main():
    print("=" * 60)
    print("🚀 СТАРТ: регистрация модели в MLflow")
    print("=" * 60)

    print(f"📄 Читаем params.yaml: {PARAMS_PATH}")
    print(f"🔗 MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"🧪 Experiment: {EXPERIMENT_NAME}")
    print(f"🏷️ Model name: {MODEL_NAME}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print("✅ MLflow tracking URI и experiment установлены")

    print("\n--- Подключение к S3 ---")
    s3 = make_s3_client()
    print(f"✅ S3-клиент создан (bucket={S3_BUCKET}, endpoint={S3_ENDPOINT})")

    tmp_dir = Path(tempfile.mkdtemp())
    print(f"📁 Временная директория: {tmp_dir}")

    # Скачиваем всё необходимое из S3
    print("\n--- Скачивание артефактов из S3 ---")
    local_model = tmp_dir / "model.joblib"
    local_metrics = tmp_dir / "cv_res.json"
    local_x_train = tmp_dir / "X_train.csv"
    local_x_test = tmp_dir / "X_test.csv"
    local_y_train = tmp_dir / "y_train.csv"
    local_y_test = tmp_dir / "y_test.csv"

    download(s3, S3_MODEL_KEY, local_model)
    download(s3, S3_METRICS_KEY, local_metrics)
    download(s3, f"{S3_DATA_PREFIX}X_train.csv", local_x_train)
    download(s3, f"{S3_DATA_PREFIX}X_test.csv", local_x_test)
    download(s3, f"{S3_DATA_PREFIX}y_train.csv", local_y_train)
    download(s3, f"{S3_DATA_PREFIX}y_test.csv", local_y_test)

    print("\n--- Загрузка модели и данных в память ---")
    model = joblib.load(local_model)
    print(f"✅ Модель загружена: {type(model).__name__}")

    X_test = pd.read_csv(local_x_test)
    y_test = pd.read_csv(local_y_test).squeeze("columns")
    print(f"✅ X_test: {X_test.shape}, y_test: {y_test.shape}")

    with open(local_metrics, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    print(f"✅ Метрики загружены: {metrics}")

    # ============================================================
    # 2. INPUT_EXAMPLE И ТЕСТОВЫЕ МЕТРИКИ
    # ============================================================
    print("\n--- Расчёт тестовых метрик ---")
    y_pred = model.predict(X_test)
    print(f"✅ Предсказания получены: shape={y_pred.shape}")

    # --- Метрики на тестовой выборке ---
    test_metrics = {
        "test_mae":  float(mean_absolute_error(y_test, y_pred)),
        "test_rmse": float(mean_squared_error(y_test, y_pred) ** 0.5),
        "test_r2":   float(r2_score(y_test, y_pred)),
    }
    print(f"✅ Метрики на тестовой выборке: {test_metrics}")

    # Объединяем метрики из cv_res.json и тестовые метрики
    all_metrics = {**metrics, **test_metrics}

    input_example = X_test.head(3)
    print(f"   input_example: {input_example.shape}")

    # ============================================================
    # 3. ЛОГИРОВАНИЕ В MLFLOW
    # ============================================================
    print("\n--- Логирование в MLflow ---")
    with mlflow.start_run(run_name="register_linear_regression") as run:
        print(f"🆔 Run ID: {run.info.run_id}")

        # --- Параметры ---
        print("📌 Логируем параметры...")
        mlflow.log_param("model_type", params["model"]["type"])
        mlflow.log_param("db_table", params["db"]["table_name"])
        mlflow.log_param("target_col", params["split"]["target_col"])
        mlflow.log_param("test_size", params["split"]["test_size"])
        mlflow.log_param("random_state", params["split"]["random_state"])
        mlflow.log_param("cv_n_splits", params["cv"]["n_splits"])
        mlflow.log_param("cv_scoring", params["cv"]["scoring"])
        for k, v in (params["model"].get("hyperparams") or {}).items():
            mlflow.log_param(f"hp_{k}", v)
        print("   ✅ Параметры залогированы")

        # --- Метрики тестовой выборки и CV ---
        print("📊 Логируем метрики...")
        for k, v in all_metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))
                print(f"   • {k} = {v}")
        print("   ✅ Метрики залогированы")

        # --- Артефакты (метрики, сплит, params.yaml, окружение) ---
        print("📦 Логируем артефакты...")
        mlflow.log_artifact(str(local_metrics), artifact_path="metrics")
        mlflow.log_artifact(str(local_x_train), artifact_path="data")
        mlflow.log_artifact(str(local_x_test), artifact_path="data")
        mlflow.log_artifact(str(local_y_train), artifact_path="data")
        mlflow.log_artifact(str(local_y_test), artifact_path="data")
        mlflow.log_artifact(PARAMS_PATH, artifact_path="config")

        req_path = Path(REQUIREMENTS_PATH)
        if req_path.exists():
            mlflow.log_artifact(str(req_path), artifact_path="config")
            print(f"   ✅ requirements.txt залогирован: {req_path}")
        else:
            print(f"   ⚠️ requirements.txt не найден по пути: {req_path}")

        print("   ✅ Артефакты залогированы (metrics/, data/, config/)")

        # --- Модель с сигнатурой и регистрацией ---
        print("🤖 Логируем и регистрируем модель...")
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(3),
            registered_model_name=MODEL_NAME,
        )
        print(f"   ✅ Модель залогирована и зарегистрирована как '{MODEL_NAME}'")

    print("\n" + "=" * 60)
    print("🎉 ГОТОВО: модель успешно зарегистрирована в MLflow")
    print("=" * 60)


if __name__ == "__main__":
    main()