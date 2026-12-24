import os
import datetime

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sqlalchemy import (
    create_engine, inspect, MetaData, Table, Column,
    Integer, Float, Boolean, UniqueConstraint,
)
from contextlib import contextmanager


# ============================================================
# ОПИСАНИЕ ПАЙПЛАЙНА
# ============================================================
# 1 Читаем CSV-файлы buildings.csv и flats.csv, переименовываем id и делаем JOIN (flats.building_id = buildings.id)
# 2 Оставляем нужные колонки, фильтруем price > 0
# 3 Удаляем дубликаты (по всем признакам, кроме flat_id)
# 4 Приводим типы данных (numeric / boolean) и рассчитываем столбцы price_per_sqm, building_age, floor_ratio, is_first_floor, is_last_floor, living_ratio, kitchen_living_ratio
# 5 Заполнение оставшихся пропусков (средним для чисел, модой для категорий)
# 6 Удаление полностью пустых или полностью unknown-признаков
# 7 Удаление выбросов по методу IQR
# 8 Проверка после обработки (остаточные пропуски, итоговый размер)
# 9 Загрузка очищенных данных в целевую таблицу БД clean_real_estate_prices


# ============================================================
# КОНФИГУРАЦИЯ
# ============================================================
DATA_DIR = "/home/mle-user/mle-project-sprint-2-final-project/mlflow_server/data"
BUILDINGS_PATH = os.path.join(DATA_DIR, "buildings.csv")
FLATS_PATH = os.path.join(DATA_DIR, "flats.csv")

DB_HOST = os.getenv("DB_DESTINATION_HOST")
DB_PORT = os.getenv("DB_DESTINATION_PORT")
DB_NAME = os.getenv("DB_DESTINATION_NAME")
DB_USER = os.getenv("DB_DESTINATION_USER")
DB_PASSWORD = os.getenv("DB_DESTINATION_PASSWORD")

TARGET_TABLE = "clean_real_estate_prices"


def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )


@contextmanager
def engine_ctx():
    """Контекстный менеджер: создаёт engine и гарантированно его закрывает."""
    engine = get_engine()
    try:
        yield engine
    finally:
        engine.dispose()
        print("🔌 Соединение с БД закрыто")


# ============================================================
# 1. СОЗДАНИЕ ЦЕЛЕВОЙ ТАБЛИЦЫ
# ============================================================
def create_table(engine):
    metadata = MetaData()

    Table(
        TARGET_TABLE,
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("flat_id", Integer, nullable=False),
        Column("building_id", Integer),
        Column("floor", Integer),
        Column("kitchen_area", Float),
        Column("living_area", Float),
        Column("rooms", Integer),
        Column("is_apartment", Boolean),
        Column("studio", Boolean),
        Column("total_area", Float),
        Column("price", Float),
        Column("build_year", Integer),
        Column("building_type_int", Integer),
        Column("latitude", Float),
        Column("longitude", Float),
        Column("ceiling_height", Float),
        Column("flats_count", Integer),
        Column("floors_total", Integer),
        Column("has_elevator", Boolean),
        Column("price_per_sqm", Float),
        Column("building_age", Integer),
        Column("floor_ratio", Float),
        Column("is_first_floor", Integer),
        Column("is_last_floor", Integer),
        Column("living_ratio", Float),
        Column("kitchen_living_ratio", Float),
        UniqueConstraint("flat_id", name="uq_clean_real_estate_prices_flat_id"),
    )

    with engine.connect() as conn:
        if not inspect(conn).has_table(TARGET_TABLE):
            metadata.create_all(conn)
            print(f"✅ Таблица {TARGET_TABLE} создана")
        else:
            print(f"ℹ️ Таблица {TARGET_TABLE} уже существует")


# ============================================================
# 2. ИЗВЛЕЧЕНИЕ (чтение CSV + JOIN buildings + flats)
# ============================================================
def extract() -> pd.DataFrame:
    print(f"📂 Читаем buildings из {BUILDINGS_PATH}")
    buildings = pd.read_csv(BUILDINGS_PATH)
    print(f"📂 Читаем flats из {FLATS_PATH}")
    flats = pd.read_csv(FLATS_PATH)

    print(f"   buildings: {buildings.shape}")
    print(f"   flats:     {flats.shape}")

    # Переименуем id, чтобы избежать конфликтов при merge
    buildings = buildings.rename(columns={"id": "building_id"})
    flats = flats.rename(columns={"id": "flat_id"})

    # JOIN: buildings.id = flats.building_id (один ко многим)
    data = flats.merge(
        buildings,
        on="building_id",
        how="inner",
        suffixes=("_flat", "_building"),
    )

    # Оставляем только нужные колонки в нужном порядке
    cols = [
        "flat_id", "building_id", "floor", "kitchen_area", "living_area",
        "rooms", "is_apartment", "studio", "total_area", "price",
        "build_year", "building_type_int", "latitude", "longitude",
        "ceiling_height", "flats_count", "floors_total", "has_elevator",
    ]
    keep = []
    for c in cols:
        if c in data.columns:
            keep.append(c)
        elif f"{c}_flat" in data.columns:
            keep.append(f"{c}_flat")
        elif f"{c}_building" in data.columns:
            keep.append(f"{c}_building")

    data = data[keep].copy()
    data.columns = [c.replace("_flat", "").replace("_building", "") for c in data.columns]

    # Фильтр по цене
    data = data[data["price"].notna() & (data["price"] > 0)].reset_index(drop=True)
    print(f"📥 После JOIN и фильтра price > 0: {len(data)} строк")
    return data


# ============================================================
# 3. ТРАНСФОРМАЦИЯ
# ============================================================
def transform(data: pd.DataFrame) -> pd.DataFrame:
    # --- 1. УДАЛЕНИЕ ДУБЛИКАТОВ ---
    feature_cols = data.columns.drop("flat_id").tolist()
    is_duplicated = data.duplicated(subset=feature_cols, keep="first")
    data = data[~is_duplicated].reset_index(drop=True)
    print(f"🧹 Удалено дубликатов: {int(is_duplicated.sum())}")

    data = data.replace(r"^\s*$", np.nan, regex=True)

    # --- 2. ПРИВЕДЕНИЕ ТИПОВ ---
    numeric_columns = [
        "build_year", "floor", "floors_total", "living_area",
        "total_area", "kitchen_area", "price", "rooms",
        "ceiling_height", "flats_count", "latitude", "longitude",
        "building_type_int",
    ]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in ["is_apartment", "studio", "has_elevator"]:
        if col in data.columns:
            data[col] = data[col].astype("boolean")

    # --- 3. РАСЧЁТ НОВЫХ ПРИЗНАКОВ ---
    current_year = datetime.datetime.now().year

    if {"price", "total_area"}.issubset(data.columns):
        data["price_per_sqm"] = np.where(
            (data["total_area"] > 0)
            & data["total_area"].notna()
            & data["price"].notna(),
            data["price"] / data["total_area"],
            np.nan,
        )

    if "build_year" in data.columns:
        data["building_age"] = current_year - data["build_year"]
        data.loc[
            (data["building_age"] < 0) | (data["building_age"] > 200),
            "building_age",
        ] = np.nan

    if {"floor", "floors_total"}.issubset(data.columns):
        data["floor_ratio"] = np.where(
            data["floors_total"] > 0,
            data["floor"] / data["floors_total"],
            np.nan,
        )

    if "floor" in data.columns:
        data["is_first_floor"] = np.where(
            data["floor"].isna(), np.nan,
            (data["floor"] == 1).astype(int),
        )

    if {"floor", "floors_total"}.issubset(data.columns):
        data["is_last_floor"] = np.where(
            data["floor"].isna() | data["floors_total"].isna(), np.nan,
            (data["floor"] == data["floors_total"]).astype(int),
        )

    if {"living_area", "total_area"}.issubset(data.columns):
        data["living_ratio"] = np.where(
            data["total_area"] > 0,
            data["living_area"] / data["total_area"],
            np.nan,
        )

    if {"kitchen_area", "living_area"}.issubset(data.columns):
        data["kitchen_living_ratio"] = np.where(
            data["living_area"] > 0,
            data["kitchen_area"] / data["living_area"],
            np.nan,
        )

    data = data.replace([np.inf, -np.inf], np.nan)

    # --- 4. ЗАПОЛНЕНИЕ ПРОПУСКОВ ---
    for col in data.columns:
        if data[col].isna().sum() == 0:
            continue
        if is_numeric_dtype(data[col]):
            fill_value = data[col].mean()
            if pd.notna(fill_value):
                data[col] = data[col].fillna(fill_value)
                print(f"✅ {col}: заполнено средним = {fill_value:.2f}")
            else:
                print(f"⚠️ {col}: невозможно заполнить")
        else:
            mode_values = data[col].mode(dropna=True)
            fill_value = mode_values.iloc[0] if len(mode_values) > 0 else "unknown"
            data[col] = data[col].fillna(fill_value)
            print(f"✅ {col}: заполнено = {fill_value}")

    # --- 5. УДАЛЕНИЕ ПОЛНОСТЬЮ ПУСТЫХ / UNKNOWN-СТОЛБЦОВ ---
    cols_to_drop = []
    for col in data.columns:
        unknown_mask = (
            data[col].astype("string").str.strip().str.lower()
            .eq("unknown").fillna(False)
        )
        if (data[col].isna() | unknown_mask).all():
            cols_to_drop.append(col)
    if cols_to_drop:
        data = data.drop(columns=cols_to_drop)
        print(f"🗑 Удалены столбцы: {cols_to_drop}")

    # --- 6. УДАЛЕНИЕ ВЫБРОСОВ (IQR) ---
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    mask = pd.Series(True, index=data.index)
    for col in numeric_cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        mask &= (data[col] >= lower) & (data[col] <= upper)
    removed = int((~mask).sum())
    data = data[mask].reset_index(drop=True)
    print(f"🔍 Удалено выбросов: {removed} строк")

    # --- 7. ПРОВЕРКА ---
    remaining_nans = data.isna().sum()
    remaining_nans = remaining_nans[remaining_nans > 0]
    print(
        f"\n📌 Остаточные пропуски:\n"
        f"{remaining_nans if len(remaining_nans) > 0 else 'Пропусков нет'}\n"
    )
    print(f"📊 Итоговый размер: {data.shape}")
    return data


# ============================================================
# 4. ЗАГРУЗКА В ЦЕЛЕВУЮ БД
# ============================================================
def load(data: pd.DataFrame, engine):
    cols_order = [
        "flat_id", "building_id", "floor", "kitchen_area", "living_area",
        "rooms", "is_apartment", "studio", "total_area", "price",
        "build_year", "building_type_int", "latitude", "longitude",
        "ceiling_height", "flats_count", "floors_total", "has_elevator",
        "price_per_sqm", "building_age", "floor_ratio",
        "is_first_floor", "is_last_floor", "living_ratio",
        "kitchen_living_ratio",
    ]
    existing_cols = [c for c in cols_order if c in data.columns]
    data = data[existing_cols]

    with engine.begin() as conn:
        data.to_sql(
            TARGET_TABLE,
            con=conn,
            if_exists="replace",
            index=False,
        )
    print(f"✅ Загружено {len(data)} строк в {TARGET_TABLE}")


# ============================================================
# MAIN
# ============================================================
def main():
    with engine_ctx() as engine:
        create_table(engine)
        raw = extract()
        clean = transform(raw)
        load(clean, engine)


if __name__ == "__main__":
    main()