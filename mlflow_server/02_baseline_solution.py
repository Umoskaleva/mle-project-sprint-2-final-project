import os
import json
import yaml
import joblib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
import boto3
from botocore.client import Config


# ============================================================
# ОПИСАНИЕ ПАЙПЛАЙНА (что делает код)
# ============================================================
# 1 Читаем params.yaml (/home/mle-user/mle-project-sprint-2-final-project/params.yaml)
# 2 Загружаем таблицу из БД PostgreSQL по params["db"]["table_name"] = clean_real_estate_prices
# 3 Удаляем ID (id, flat_id, building_id) и утечку price_per_sqm, отделяем таргет params["split"]["target_col"] = price → y
# 4 Приводим булевы признаки к int, делим колонки на numeric и categorical
# 5 Строим ColumnTransformer: numeric → SimpleImputer(median) + StandardScaler; categorical → SimpleImputer(most_frequent) + OneHotEncoder
# 6 Делаем стратифицированный train/test split (test_size, random_state из params["split"]) по 10 бинам цены
# 7 Обучаем препроцессор на train и трансформируем train/test
# 8 Сохраняем X_train, X_test, y_train, y_test в S3 (mle-project-sprint-2-final-project/data/)
# 9 Обучаем модель params["model"]["type"] с params["model"]["hyperparams"] на train
# 10 Сохраняем модель только в S3 (mle-project-sprint-2-final-project/models/model.joblib)
# 11 Валидация: MAE, RMSE, R² на test + кросс-валидация на train (params["cv"])
# 12 Сохраняем метрики только в S3 (mle-project-sprint-2-final-project/metrics/cv_res.json)


# ============================================================
# 0. КОНФИГ
# ============================================================
PARAMS_PATH = "/home/mle-user/mle-project-sprint-2-final-project/params.yaml"

with open(PARAMS_PATH, "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

DB_HOST = os.getenv("DB_DESTINATION_HOST")
DB_PORT = os.getenv("DB_DESTINATION_PORT")
DB_NAME = os.getenv("DB_DESTINATION_NAME")
DB_USER = os.getenv("DB_DESTINATION_USER")
DB_PASSWORD = os.getenv("DB_DESTINATION_PASSWORD")

TABLE = params["db"]["table_name"]              # clean_real_estate_prices
TARGET_COL = params["split"]["target_col"]      # price
TEST_SIZE = params["split"]["test_size"]        # 0.2
RANDOM_STATE = params["split"]["random_state"]  # 42

MODEL_TYPE = params["model"]["type"]            # linear_regression
HYPERPARAMS = params["model"]["hyperparams"]    # {}

CV_N_SPLITS = params["cv"]["n_splits"]
CV_N_JOBS = params["cv"]["n_jobs"]
CV_SCORING = params["cv"]["scoring"]

METRICS_FILE = params.get("metrics", {}).get("output_file", "cv_res.json")

# S3 (Yandex Object Storage)
S3_ENDPOINT = os.getenv("MLFLOW_S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_BUCKET = os.getenv("S3_BUCKET_NAME")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

# Префиксы (папки) в S3
S3_ROOT = "mle-project-sprint-2-final-project"
S3_DATA_PREFIX = f"{S3_ROOT}/data/"
S3_MODELS_PREFIX = f"{S3_ROOT}/models/"
S3_METRICS_PREFIX = f"{S3_ROOT}/metrics/"
S3_MODEL_KEY = f"{S3_MODELS_PREFIX}model.joblib"
S3_METRICS_KEY = f"{S3_METRICS_PREFIX}{METRICS_FILE}"

engine = create_engine(
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ============================================================
# 1. ЗАГРУЗКА ИЗ БД
# ============================================================
with engine.connect() as conn:
    data = pd.read_sql(f"SELECT * FROM {TABLE}", conn)
print(f"📥 Загружено из БД {TABLE}: {data.shape}")

# ============================================================
# 2. ПРЕДОБРАБОТКА ПРИЗНАКОВ
# ============================================================
drop_cols = ["id", "flat_id", "building_id", "price_per_sqm"]
X = data.drop(columns=[c for c in drop_cols if c in data.columns] + [TARGET_COL], errors="ignore")
y = data[TARGET_COL].astype(float)

bool_cols = [c for c in X.columns if X[c].dtype == "bool" or str(X[c].dtype) == "boolean"]
for c in bool_cols:
    X[c] = X[c].astype(int)

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ],
    remainder="drop",
)

# ============================================================
# 3. СТРАТИФИЦИРОВАННЫЙ СПЛИТ ПО БИНАМ ЦЕНЫ
# ============================================================
price_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=price_bins,
)

# ============================================================
# 4. ПРЕОБРАЗОВАНИЕ ПРИЗНАКОВ
# ============================================================
X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

# ============================================================
# 5. ПОДГОТОВКА СПЛИТА В DATAFRAME
# ============================================================
def to_frame(arr, prefix="f"):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr, columns=[f"{prefix}_{i}" for i in range(arr.shape[1])])

X_train_df = to_frame(X_train_prep, "x")
X_test_df = to_frame(X_test_prep, "x")
y_train_df = pd.DataFrame({TARGET_COL: y_train.values})
y_test_df = pd.DataFrame({TARGET_COL: y_test.values})

split_frames = {
    "X_train.csv": X_train_df,
    "X_test.csv": X_test_df,
    "y_train.csv": y_train_df,
    "y_test.csv": y_test_df,
}

# ============================================================
# 6. ОБУЧЕНИЕ МОДЕЛИ
# ============================================================
if MODEL_TYPE == "linear_regression":
    model = LinearRegression(**HYPERPARAMS)
else:
    raise ValueError(f"Unsupported model type: {MODEL_TYPE}")

model.fit(X_train_prep, y_train.values)
print(f"🤖 Модель {MODEL_TYPE} обучена")

# ============================================================
# 7. ЗАГРУЗКА СПЛИТА И МОДЕЛИ В S3
# ============================================================
if not all([AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET]):
    print("⚠️ AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / S3_BUCKET_NAME не заданы — пропускаем S3")
    s3_client = None
else:
    s3_client = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        config=Config(signature_version="s3v4"),
        region_name="ru-central1",
    )

    # Явно создаём "директории" (пустые объекты с ключами, оканчивающимися на /)
    for prefix in (f"{S3_ROOT}/", S3_DATA_PREFIX, S3_MODELS_PREFIX, S3_METRICS_PREFIX):
        s3_client.put_object(Bucket=S3_BUCKET, Key=prefix, Body=b"")
    print(f"📁 Созданы S3-префиксы: {S3_ROOT}/, {S3_DATA_PREFIX}, {S3_MODELS_PREFIX}, {S3_METRICS_PREFIX}")

    # Загружаем сплит в S3 (через временные файлы)
    for fname, df in split_frames.items():
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            df.to_csv(tmp.name, index=False)
            tmp_path = tmp.name
        try:
            s3_client.upload_file(
                Filename=tmp_path,
                Bucket=S3_BUCKET,
                Key=f"{S3_DATA_PREFIX}{fname}",
            )
        finally:
            os.remove(tmp_path)
    print(f"☁️ Сплит загружен в S3: s3://{S3_BUCKET}/{S3_DATA_PREFIX}")

    # Сохраняем модель только в S3 (через временный файл)
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        joblib.dump(model, tmp_path)
        s3_client.upload_file(
            Filename=tmp_path,
            Bucket=S3_BUCKET,
            Key=S3_MODEL_KEY,
        )
        print(f"☁️ Модель загружена в S3: s3://{S3_BUCKET}/{S3_MODEL_KEY}")
    finally:
        os.remove(tmp_path)

# ============================================================
# 8. ВАЛИДАЦИЯ И МЕТРИКИ (на данных в памяти)
# ============================================================
pred = model.predict(X_test_prep)

metrics = {
    "mae": float(mean_absolute_error(y_test.values, pred)),
    "rmse": float(root_mean_squared_error(y_test.values, pred)),
    "r2": float(r2_score(y_test.values, pred)),
}

if MODEL_TYPE == "linear_regression":
    cv_model = LinearRegression(**HYPERPARAMS)
else:
    raise ValueError(f"Unsupported model type: {MODEL_TYPE}")

cv_scores = cross_val_score(
    cv_model,
    X_train_prep,
    y_train.values,
    cv=CV_N_SPLITS,
    scoring=CV_SCORING,
    n_jobs=CV_N_JOBS,
)
metrics["cv_mean_score"] = float(cv_scores.mean())
metrics["cv_std_score"] = float(cv_scores.std())

print("📊 Метрики:")
print(json.dumps(metrics, indent=2, ensure_ascii=False))

# ============================================================
# 9. СОХРАНЕНИЕ МЕТРИК ТОЛЬКО В S3
# ============================================================
if s3_client is not None and S3_BUCKET:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(metrics, tmp, indent=2, ensure_ascii=False)
        tmp_path = tmp.name
    try:
        s3_client.upload_file(
            Filename=tmp_path,
            Bucket=S3_BUCKET,
            Key=S3_METRICS_KEY,
        )
        print(f"☁️ Метрики загружены в S3: s3://{S3_BUCKET}/{S3_METRICS_KEY}")
    finally:
        os.remove(tmp_path)
else:
    print("⚠️ S3-клиент недоступен — метрики не сохранены")