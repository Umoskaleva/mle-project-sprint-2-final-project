git clone git@github.com:Umoskaleva/mle-project-sprint-2-final-project.git
cd mle-project-sprint-2-final-project
pip install -r requirements.txt

mle-project-sprint-2-final-project/
├── mlflow_server/
│   ├── README.md                 # инструкция по запуску сервера
│   ├── 01_start_server.sh        # команда запуска Tracking Server
│   ├── 02_baseline_solution.py   # решение 1 этапа (baseline модель)
│   └── 03_register_baseline.py   # регистрация baseline в Model Registry
│
└── model_improvement/
    ├── README.md
    ├── requirements.txt          # зависимости для этапов 2-5
    ├── 01_feature_engineering.py # создание и отбор признаков
    ├── 02_hyperparameter_tuning.py # тюнинг с логированием в MLflow


1. Запуск Tracking Server: 

Запуск: sh mlflow_server/01_start_server.sh
Пароли из .env

export MLFLOW_LOGGING_LEVEL=DEBUG
export MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net
export AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID
export AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY
export AWS_BUCKET_NAME=$S3_BUCKET_NAME
export MLFLOW_SQLALCHEMYSTORE_POOL_SIZE=2
export MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW=1
export MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE=60

mlflow server \
  --workers 1 \
  --backend-store-uri "postgresql://${DB_DESTINATION_USER}:${DB_DESTINATION_PASSWORD}@${DB_DESTINATION_HOST}:${DB_DESTINATION_PORT}/${DB_DESTINATION_NAME}?sslmode=verify-full&sslrootcert=${CA_CERT_PATH}" \
    --default-artifact-root s3://$AWS_BUCKET_NAME \
    --no-serve-artifacts \
    --host 127.0.0.1 \
    --port 5001


