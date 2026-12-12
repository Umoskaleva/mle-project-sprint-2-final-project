project_root/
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