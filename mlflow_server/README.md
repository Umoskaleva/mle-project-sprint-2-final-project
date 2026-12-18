# MLE Project Sprint 2 — Final Project
Учебный проект по машинному обучению: baseline-модель, feature engineering и подбор гиперпараметров с логированием экспериментов в MLflow.

# Клонирование и установка
bash
git clone git@github.com:Umoskaleva/mle-project-sprint-2-final-project.git

cd mle-project-sprint-2-final-project

pip install -r requirements.txt

Зависимости для этапов 2–5 находятся в model_improvement/requirements.txt.


Структура проекта
```text
mle-project-sprint-2-final-project/
├── mlflow_server/
│   ├── README.md                 # инструкция по запуску сервера
│   ├── 01_start_server.sh        # команда запуска Tracking Server
│   ├── 02_baseline_solution.py   # решение 1 этапа (baseline модель)
│   └── 03_register_baseline.py   # регистрация baseline в Model Registry
│
└── model_improvement/
    ├── README.md
    ├── requirements.txt          # зависимости для этапов 2–5
    ├── 01_feature_engineering.py # создание и отбор признаков
    └── 02_hyperparameter_tuning.py # тюнинг с логированием в MLflow
```

# Запуск MLflow Tracking Server
Запуск сервера:

bash
sh mlflow_server/01_start_server.sh

Пароли и доступы берутся из .env.

Переменные окружения
bash
export MLFLOW_LOGGING_LEVEL=DEBUG

export MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net

export AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID

export AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY

export AWS_BUCKET_NAME=$S3_BUCKET_NAME

export MLFLOW_SQLALCHEMYSTORE_POOL_SIZE=2

export MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW=1

export MLFLOW_SQLALCHEMYSTORE_POOL_RECYCLE=60



Необходимые переменные .env

env

DB_DESTINATION_USER= 
DB_DESTINATION_PASSWORD= 
DB_DESTINATION_HOST= 
DB_DESTINATION_PORT= 
DB_DESTINATION_NAME= 
CA_CERT_PATH= 

AWS_ACCESS_KEY_ID= 
AWS_SECRET_ACCESS_KEY= 
S3_BUCKET_NAME= 

# Этапы проекта
Baseline-модель — mlflow_server/02_baseline_solution.py.

Регистрация baseline — mlflow_server/03_register_baseline.py.

Feature engineering — model_improvement/01_feature_engineering.py.

Подбор гиперпараметров — model_improvement/02_hyperparameter_tuning.py.

# Примечания
Tracking Server слушает 127.0.0.1:5001.

Артефакты сохраняются в S3-совместимое хранилище Yandex Cloud.

Метаданные экспериментов хранятся в PostgreSQL.

Перед запуском убедитесь, что переменные окружения загружены в текущую оболочку.