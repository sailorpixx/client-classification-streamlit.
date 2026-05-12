# Информационная система классификации клиентов компании
# Streamlit + SQLite + scikit-learn

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple, Dict, Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
MODEL_DIR = APP_DIR / "models"
DB_DIR = APP_DIR / "db"
MODEL_PATH = MODEL_DIR / "client_activity_model.joblib"
DB_PATH = DB_DIR / "clients_ml.db"

TARGET_COL = "Покупательская активность"
ID_COL = "id"

st.set_page_config(
    page_title="Классификация клиентов",
    page_icon="📊",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem;}
    div[data-testid="stMetric"] {background: #f7f7fb; border: 1px solid #ececf3; padding: 14px; border-radius: 14px;}
    </style>
    """,
    unsafe_allow_html=True
)


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Читает CSV с учетом возможного разделителя."""
    try:
        df = pd.read_csv(path)
        if df.shape[1] == 1 and ";" in df.columns[0]:
            df = pd.read_csv(path, sep=";")
        return df
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


def normalize_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Преобразует числовые столбцы, которые могли прочитаться как текст."""
    result = df.copy()
    result.columns = [str(c).strip() for c in result.columns]

    for col in result.columns:
        if result[col].dtype == "object":
            prepared = (
                result[col]
                .astype(str)
                .str.strip()
                .str.replace("\u00a0", "", regex=False)
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
            converted = pd.to_numeric(prepared, errors="coerce")
            not_empty = prepared.ne("") & prepared.ne("nan") & prepared.ne("None")
            if not_empty.sum() > 0 and converted[not_empty].notna().mean() >= 0.9:
                result[col] = converted

    return result


@st.cache_data
def load_source_data(
    market_file_path: str,
    market_money_path: str,
    market_time_path: str,
    money_path: str
) -> Dict[str, pd.DataFrame]:
    """Загружает исходные таблицы."""
    return {
        "market_file": read_csv_safely(Path(market_file_path)),
        "market_money": read_csv_safely(Path(market_money_path)),
        "market_time": read_csv_safely(Path(market_time_path)),
        "money": read_csv_safely(Path(money_path)),
    }


def prepare_dataset(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Объединяет исходные таблицы и формирует единую витрину данных по клиентам."""
    market_file = tables["market_file"].copy()
    market_money = tables["market_money"].copy()
    market_time = tables["market_time"].copy()
    money = tables["money"].copy()

    market_file = normalize_numeric_columns(market_file)
    market_money = normalize_numeric_columns(market_money)
    market_time = normalize_numeric_columns(market_time)
    money = normalize_numeric_columns(money)

    money_pivot = (
        market_money
        .pivot_table(index=ID_COL, columns="Период", values="Выручка", aggfunc="sum")
        .reset_index()
    )
    money_pivot.columns = [ID_COL if c == ID_COL else f"Выручка_{c}" for c in money_pivot.columns]

    time_pivot = (
        market_time
        .pivot_table(index=ID_COL, columns="Период", values="минут", aggfunc="sum")
        .reset_index()
    )
    time_pivot.columns = [ID_COL if c == ID_COL else f"Время_{c}" for c in time_pivot.columns]

    df = market_file.merge(money_pivot, on=ID_COL, how="left")
    df = df.merge(time_pivot, on=ID_COL, how="left")
    df = df.merge(money, on=ID_COL, how="left")

    # На всякий случай убираем полные дубли.
    df = df.drop_duplicates()
    df = normalize_numeric_columns(df)

    return df


def save_to_sqlite(df: pd.DataFrame) -> None:
    """Сохраняет подготовленную витрину данных в SQLite."""
    DB_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("clients_dataset", conn, if_exists="replace", index=False)


def get_db_info() -> Tuple[int, list[str]]:
    """Возвращает краткую информацию о таблице в БД."""
    if not DB_PATH.exists():
        return 0, []
    with sqlite3.connect(DB_PATH) as conn:
        rows_count = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM clients_dataset", conn)["cnt"].iloc[0]
        columns = pd.read_sql_query("PRAGMA table_info(clients_dataset)", conn)["name"].tolist()
    return int(rows_count), columns


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Разделяет данные на признаки и целевую переменную."""
    work = df.copy()
    work = work.dropna(subset=[TARGET_COL])

    y = work[TARGET_COL]
    X = work.drop(columns=[TARGET_COL, ID_COL], errors="ignore")

    return X, y


def build_pipeline(model_name: str, X: pd.DataFrame) -> Pipeline:
    """Создает ML pipeline: предобработка + классификатор."""
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop"
    )

    if model_name == "Логистическая регрессия":
        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    elif model_name == "Градиентный бустинг":
        model = GradientBoostingClassifier(random_state=42)
    elif model_name == "K-ближайших соседей":
        model = KNeighborsClassifier(n_neighbors=7)
    else:
        model = RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42
        )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def compare_models(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Обучает несколько моделей и возвращает таблицу сравнения с лучшей моделью."""
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    model_names = [
        "Логистическая регрессия",
        "Случайный лес",
        "Градиентный бустинг",
        "K-ближайших соседей"
    ]

    positive_label = "Снизилась" if "Снизилась" in set(y.astype(str)) else sorted(y.astype(str).unique())[-1]
    rows: list[dict[str, Any]] = []
    best_bundle: Dict[str, Any] | None = None
    best_score = -1.0

    for name in model_names:
        pipeline = build_pipeline(name, X_train)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        row: dict[str, Any] = {
            "Модель": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "Recall": recall_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, pos_label=positive_label, zero_division=0),
            "F1 weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }

        if hasattr(pipeline, "predict_proba") and len(pipeline.classes_) == 2:
            class_list = list(pipeline.classes_)
            positive_index = class_list.index(positive_label) if positive_label in class_list else 1
            proba = pipeline.predict_proba(X_test)[:, positive_index]
            y_test_bin = (y_test == positive_label).astype(int)
            row["ROC-AUC"] = roc_auc_score(y_test_bin, proba)
        else:
            row["ROC-AUC"] = np.nan

        rows.append(row)

        # Главный критерий выбора модели — F1-score для класса «Снизилась».
        # ROC-AUC оставлен как дополнительная общая метрика и используется только
        # как дополнительный критерий при равном F1-score.
        selection_score = row["F1-score"]
        tie_breaker_score = row["ROC-AUC"] if pd.notna(row["ROC-AUC"]) else -1.0
        current_best_tie = -1.0
        if best_bundle is not None:
            current_best_tie = best_bundle["metrics"].get("roc_auc")
            if current_best_tie is None:
                current_best_tie = -1.0

        if (selection_score > best_score) or (selection_score == best_score and tie_breaker_score > current_best_tie):
            best_score = float(selection_score)
            best_bundle = {
                "pipeline": pipeline,
                "columns": X.columns.tolist(),
                "metrics": {
                    "accuracy": row["Accuracy"],
                    "f1_weighted": row["F1 weighted"],
                    "roc_auc": None if pd.isna(row["ROC-AUC"]) else row["ROC-AUC"],
                    "confusion_matrix": confusion_matrix(y_test, y_pred, labels=pipeline.classes_),
                    "classes": list(pipeline.classes_),
                    "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
                    "X_columns": X.columns.tolist(),
                    "model_name": name,
                    "comparison_table": None
                }
            }

    results_df = pd.DataFrame(rows)
    # Таблица сортируется по основному критерию выбора модели — F1-score класса «Снизилась».
    results_df = results_df.sort_values(["F1-score", "ROC-AUC"], ascending=False, na_position="last").reset_index(drop=True)

    if best_bundle is None:
        raise RuntimeError("Не удалось обучить модели для сравнения.")

    best_bundle["metrics"]["comparison_table"] = results_df.to_dict(orient="records")
    return results_df, best_bundle


def save_model_bundle(bundle: Dict[str, Any]) -> None:
    """Сохраняет обученную модель и связанные метрики."""
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)


def train_model(df: pd.DataFrame, model_name: str, test_size: float) -> Dict[str, Any]:
    """Обучает модель и возвращает метрики."""
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    pipeline = build_pipeline(model_name, X_train)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    metrics: Dict[str, Any] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=pipeline.classes_),
        "classes": list(pipeline.classes_),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "X_columns": X.columns.tolist(),
        "model_name": model_name
    }

    if hasattr(pipeline, "predict_proba") and len(pipeline.classes_) == 2:
        proba = pipeline.predict_proba(X_test)[:, 1]
        y_test_bin = (y_test == pipeline.classes_[1]).astype(int)
        metrics["roc_auc"] = roc_auc_score(y_test_bin, proba)
    else:
        metrics["roc_auc"] = None

    save_model_bundle({
        "pipeline": pipeline,
        "columns": X.columns.tolist(),
        "metrics": metrics
    })

    return metrics


def load_model_bundle() -> Dict[str, Any] | None:
    """Загружает сохраненную модель."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict_for_clients(df: pd.DataFrame) -> pd.DataFrame:
    """Выполняет классификацию клиентов на основе сохраненной модели."""
    bundle = load_model_bundle()
    if bundle is None:
        raise RuntimeError("Модель еще не обучена.")

    pipeline: Pipeline = bundle["pipeline"]
    feature_columns = bundle["columns"]

    X = df.drop(columns=[TARGET_COL, ID_COL], errors="ignore")
    X = X.reindex(columns=feature_columns)

    result = df[[ID_COL]].copy()
    if TARGET_COL in df.columns:
        result["Фактический класс"] = df[TARGET_COL].values

    result["Предсказанный класс"] = pipeline.predict(X)

    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X)
        for idx, cls in enumerate(pipeline.classes_):
            result[f"Вероятность: {cls}"] = proba[:, idx]

    # Добавим несколько полезных бизнес-показателей в итоговую таблицу.
    extra_cols = [
        "Прибыль",
        "Выручка_препредыдущий_месяц",
        "Выручка_предыдущий_месяц",
        "Выручка_текущий_месяц",
        "Длительность",
        "Акционные_покупки",
        "Страниц_за_визит"
    ]
    for col in extra_cols:
        if col in df.columns:
            result[col] = df[col].values

    return result


def show_metric_cards(df: pd.DataFrame) -> None:
    """Выводит основные показатели загруженных данных."""
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Клиентов", f"{df[ID_COL].nunique():,}".replace(",", " "))
    c2.metric("Признаков", len(df.columns) - 2 if TARGET_COL in df.columns else len(df.columns) - 1)

    if TARGET_COL in df.columns:
        c3.metric("Классов", df[TARGET_COL].nunique())
        most_common = df[TARGET_COL].value_counts().idxmax()
        c4.metric("Наиболее частый класс", str(most_common))
    else:
        c3.metric("Классов", "нет")
        c4.metric("Целевой признак", "не найден")



def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет понятные бизнес-показатели для аналитической вкладки."""
    result = df.copy()

    revenue_cols = [c for c in result.columns if c.startswith("Выручка_")]
    numeric_candidates = revenue_cols + [
        "Прибыль", "Акционные_покупки", "Страниц_за_визит",
        "Ошибка_сервиса", "Неоплаченные_продукты_штук_квартал"
    ]
    for col in numeric_candidates:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    current_col = "Выручка_текущий_месяц"
    prev_col = "Выручка_предыдущий_месяц"
    prev_typo_col = "Выручка_предыдцщий_месяц"
    preprev_col = "Выручка_препредыдущий_месяц"

    if prev_col not in result.columns and prev_typo_col in result.columns:
        result[prev_col] = result[prev_typo_col]

    if current_col in result.columns and prev_col in result.columns:
        result["Изменение_выручки"] = result[current_col] - result[prev_col]
        result["Темп_изменения_выручки_%"] = np.where(
            result[prev_col].fillna(0).abs() > 0,
            (result[current_col] - result[prev_col]) / result[prev_col].replace(0, np.nan) * 100,
            np.nan
        )

    if current_col in result.columns and prev_col in result.columns and preprev_col in result.columns:
        result["Средняя_выручка_3_мес"] = result[[preprev_col, prev_col, current_col]].mean(axis=1)

    if "Прибыль" in result.columns and current_col in result.columns:
        result["Рентабельность_клиента"] = np.where(
            result[current_col].fillna(0).abs() > 0,
            result["Прибыль"] / result[current_col],
            np.nan
        )

    return result


def get_risk_probability_column(predictions: pd.DataFrame) -> str | None:
    """Находит столбец с вероятностью класса снижения активности."""
    for col in predictions.columns:
        if col.startswith("Вероятность:") and "Снизилась" in col:
            return col
    return None


def risk_level_from_probability(value: float | int | None) -> str:
    """Переводит вероятность снижения активности в понятный уровень риска."""
    if pd.isna(value):
        return "Не рассчитан"
    value = float(value)
    if value >= 0.75:
        return "Критический риск"
    if value >= 0.50:
        return "Высокий риск"
    if value >= 0.30:
        return "Средний риск"
    return "Низкий риск"


def business_group_from_prediction(row: pd.Series) -> str:
    """Формирует бизнес-группу клиента на основе класса и вероятности."""
    predicted = str(row.get("Предсказанный класс", row.get(TARGET_COL, "")))
    probability = row.get("Вероятность снижения активности", np.nan)
    profit = row.get("Прибыль", np.nan)

    if "Снизилась" in predicted:
        if pd.notna(probability) and probability >= 0.75:
            return "1. Срочно удерживать"
        return "2. Контроль активности"

    if pd.notna(profit) and profit >= 4:
        return "3. Развивать прибыльных"
    return "4. Поддерживать стабильных"


def make_recommendation(row: pd.Series) -> str:
    """Формирует простую управленческую рекомендацию по клиенту."""
    group = str(row.get("Бизнес-группа", ""))
    revenue_change = row.get("Изменение_выручки", np.nan)
    profit = row.get("Прибыль", np.nan)
    unpaid = row.get("Неоплаченные_продукты_штук_квартал", np.nan)
    errors = row.get("Ошибка_сервиса", np.nan)
    promo_share = row.get("Акционные_покупки", np.nan)

    if "Срочно удерживать" in group:
        if pd.notna(revenue_change) and revenue_change < 0:
            return "Приоритетный звонок менеджера: выяснить причину падения и предложить удерживающее условие"
        return "Персональное предложение и контроль следующего заказа"

    if "Контроль активности" in group:
        if pd.notna(unpaid) and unpaid > 3:
            return "Проверить неоплаченные товары и снять барьер для повторной покупки"
        if pd.notna(errors) and errors > 4:
            return "Проверить проблемы сервиса: ошибки могут мешать заказу"
        return "Поставить клиента в еженедельный контроль менеджера"

    if "Развивать прибыльных" in group:
        return "Сохранить условия и предложить дополнительные категории товаров"

    if pd.notna(promo_share) and promo_share > 0.6:
        return "Не увеличивать скидки без проверки маржинальности"
    if pd.notna(profit) and profit < 2:
        return "Работать аккуратно: клиент стабильный, но прибыльность невысокая"
    return "Поддерживать текущую коммуникацию"


def prepare_predictions_for_business(work_df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет риск, бизнес-группу и рекомендации к таблице прогнозов."""
    result = work_df.copy()
    risk_col = get_risk_probability_column(result)
    if risk_col:
        result["Вероятность снижения активности"] = pd.to_numeric(result[risk_col], errors="coerce")
    elif "Вероятность снижения активности" not in result.columns:
        base_class = result.get("Предсказанный класс", result.get(TARGET_COL, pd.Series(index=result.index, dtype=object)))
        result["Вероятность снижения активности"] = np.where(
            base_class.astype(str).str.contains("Снизилась", na=False),
            1.0,
            0.0
        )

    result["Уровень риска"] = result["Вероятность снижения активности"].apply(risk_level_from_probability)
    result["Бизнес-группа"] = result.apply(business_group_from_prediction, axis=1)
    result["Рекомендация"] = result.apply(make_recommendation, axis=1)
    return result




def show_ml_usage_explanation(bundle: Dict[str, Any] | None) -> None:
    """Показывает, используется ли ML-модель в аналитике."""
    st.subheader("Как ML-модель используется в аналитике")

    if bundle is None:
        st.warning(
            "Модель пока не обучена. Ниже аналитика строится по фактическому классу из исходного датасета. "
            "Чтобы увидеть работу ML-модели, сначала нажмите кнопку сравнения или обучения модели на вкладке 3."
        )
        st.markdown(
            """
            **Текущий режим:** демонстрационный расчет по фактическому классу.  
            **Рабочий режим после обучения:** модель прогнозирует класс клиента и вероятность снижения активности, а аналитика строится уже по этим прогнозам.
            """
        )
    else:
        metrics = bundle.get("metrics", {})
        model_name = metrics.get("model_name", "сохраненная модель")
        f1_info = ""
        if metrics.get("comparison_table"):
            try:
                comparison = pd.DataFrame(metrics["comparison_table"])
                if not comparison.empty and "F1-score" in comparison.columns:
                    f1_value = float(comparison.iloc[0]["F1-score"])
                    f1_info = f" Основной критерий выбора – F1-score класса «Снизилась»: {f1_value:.3f}."
            except Exception:
                f1_info = ""

        st.success(
            f"Аналитика построена на прогнозах выбранной ML-модели: {model_name}." + f1_info
        )
        st.markdown(
            """
            **Что делает модель:** для каждого клиента рассчитывает предсказанный класс и вероятность снижения активности.  
            **Что делает аналитика:** берет эти прогнозы и переводит их в простые рабочие группы для менеджера.
            """
        )

    st.code(
        """Данные клиента
    ↓
ML-модель: predict / predict_proba
    ↓
Предсказанный класс + вероятность снижения активности
    ↓
Бизнес-группа клиента
    ↓
Выводы, приоритеты и рекомендации менеджеру""",
        language="text"
    )


def show_prediction_audit_table(work_df: pd.DataFrame) -> None:
    """Показывает таблицу, где видно факт, прогноз, вероятность и итоговую группу."""
    st.subheader("Проверка использования модели: факт, прогноз и рабочая группа")

    audit_cols = [
        ID_COL,
        "Фактический класс",
        "Предсказанный класс",
        "Вероятность снижения активности",
        "Уровень риска",
        "Бизнес-группа",
        "Прибыль",
        "Выручка_текущий_месяц",
        "Рекомендация"
    ]
    audit_cols = [c for c in audit_cols if c in work_df.columns]

    if not audit_cols:
        st.info("Нет данных для отображения таблицы проверки прогноза.")
        return

    view = work_df.copy()
    if "Вероятность снижения активности" in view.columns:
        view["Вероятность снижения активности"] = pd.to_numeric(
            view["Вероятность снижения активности"], errors="coerce"
        ).round(3)

    if "Вероятность снижения активности" in view.columns and "Прибыль" in view.columns:
        view = view.sort_values(
            ["Вероятность снижения активности", "Прибыль"],
            ascending=[False, False]
        )

    st.dataframe(view[audit_cols].head(100), use_container_width=True)
    st.caption(
        "Эта таблица показывает прямую связь между ML-моделью и аналитикой: сначала модель выдает прогноз и вероятность риска, "
        "после этого система назначает бизнес-группу и рекомендацию."
    )

def show_business_conclusions(work_df: pd.DataFrame, class_col: str) -> None:
    """Выводит короткие выводы, которые понятны на защите."""
    st.subheader("Короткие выводы для руководителя")

    if class_col not in work_df.columns or len(work_df) == 0:
        st.info("Недостаточно данных для формирования выводов.")
        return

    risk_mask = work_df[class_col].astype(str).str.contains("Снизилась", na=False)
    risk_share = risk_mask.mean() * 100
    stable_share = 100 - risk_share

    conclusions = []
    conclusions.append(f"Клиентская база разделена на две основные группы: стабильные клиенты ({stable_share:.1f}%) и клиенты со снижением активности ({risk_share:.1f}%).")

    if "Прибыль" in work_df.columns:
        profit = pd.to_numeric(work_df["Прибыль"], errors="coerce")
        risk_profit = profit[risk_mask].sum()
        total_profit = profit.sum()
        if pd.notna(total_profit) and total_profit != 0:
            conclusions.append(f"Клиенты в зоне риска дают {risk_profit / total_profit * 100:.1f}% общей прибыли, поэтому их нельзя просто исключать из работы.")

    if "Выручка_текущий_месяц" in work_df.columns:
        revenue = pd.to_numeric(work_df["Выручка_текущий_месяц"], errors="coerce")
        risk_rev = revenue[risk_mask].mean()
        stable_rev = revenue[~risk_mask].mean()
        if pd.notna(risk_rev) and pd.notna(stable_rev):
            diff = stable_rev - risk_rev
            if diff > 0:
                conclusions.append(f"Средняя текущая выручка стабильных клиентов выше на {diff:.2f}, что подтверждает практический смысл выделения группы риска.")
            else:
                conclusions.append("Средняя текущая выручка клиентов в зоне риска остается значимой, поэтому приоритетом является удержание, а не отказ от работы с ними.")

    if "Ошибка_сервиса" in work_df.columns:
        errors = pd.to_numeric(work_df["Ошибка_сервиса"], errors="coerce")
        risk_errors = errors[risk_mask].mean()
        stable_errors = errors[~risk_mask].mean()
        if pd.notna(risk_errors) and pd.notna(stable_errors) and risk_errors > stable_errors:
            conclusions.append("У клиентов со снижением активности в среднем больше ошибок сервиса, поэтому часть падения активности может быть связана с качеством взаимодействия.")

    if "Страниц_за_визит" in work_df.columns:
        pages = pd.to_numeric(work_df["Страниц_за_визит"], errors="coerce")
        risk_pages = pages[risk_mask].mean()
        stable_pages = pages[~risk_mask].mean()
        if pd.notna(risk_pages) and pd.notna(stable_pages) and risk_pages < stable_pages:
            conclusions.append("Клиенты из группы риска просматривают меньше страниц за визит, то есть их вовлеченность ниже.")

    for item in conclusions[:5]:
        st.success(item)


def show_business_groups(work_df: pd.DataFrame) -> None:
    """Показывает понятное разбиение на бизнес-группы."""
    st.subheader("Разбиение клиентов на рабочие группы")
    if "Бизнес-группа" not in work_df.columns:
        st.info("Рабочие группы будут рассчитаны после обучения модели.")
        return

    group_counts = work_df["Бизнес-группа"].value_counts().sort_index()
    c1, c2 = st.columns([1, 2])
    with c1:
        st.dataframe(group_counts.rename("Количество клиентов"), use_container_width=True)
    with c2:
        st.bar_chart(group_counts)

    st.write("Смысл групп простой: сначала обрабатываются клиенты из группы «Срочно удерживать», затем клиенты на контроле, после этого – прибыльные стабильные клиенты для развития продаж.")


def main() -> None:
    st.title("Информационная система классификации клиентов компании")
    st.caption("Streamlit-приложение для загрузки клиентских данных, обучения ML-модели и анализа покупательской активности. Версия 1.6")

    with st.sidebar:
        st.header("Файлы данных")
        st.write("По умолчанию используются файлы из папки `data`.")

        uploaded_market_file = st.file_uploader("market_file.csv", type=["csv"], key="market_file")
        uploaded_market_money = st.file_uploader("market_money.csv", type=["csv"], key="market_money")
        uploaded_market_time = st.file_uploader("market_time.csv", type=["csv"], key="market_time")
        uploaded_money = st.file_uploader("money.csv", type=["csv"], key="money")

        use_uploaded = all([uploaded_market_file, uploaded_market_money, uploaded_market_time, uploaded_money])

    if use_uploaded:
        temp_dir = APP_DIR / "uploaded"
        temp_dir.mkdir(exist_ok=True)
        paths = {}
        for key, file in {
            "market_file": uploaded_market_file,
            "market_money": uploaded_market_money,
            "market_time": uploaded_market_time,
            "money": uploaded_money,
        }.items():
            path = temp_dir / f"{key}.csv"
            path.write_bytes(file.getvalue())
            paths[key] = str(path)
    else:
        paths = {
            "market_file": str(DATA_DIR / "market_file.csv"),
            "market_money": str(DATA_DIR / "market_money.csv"),
            "market_time": str(DATA_DIR / "market_time.csv"),
            "money": str(DATA_DIR / "money.csv"),
        }

    try:
        tables = load_source_data(
            paths["market_file"],
            paths["market_money"],
            paths["market_time"],
            paths["money"]
        )
        df = prepare_dataset(tables)
    except Exception as exc:
        st.error(f"Не удалось загрузить данные: {exc}")
        st.stop()

    tabs = st.tabs([
        "1. Данные",
        "2. База данных",
        "3. Обучение модели",
        "4. Классификация",
        "5. Аналитика"
    ])

    with tabs[0]:
        st.subheader("Подготовленная витрина клиентских данных")
        show_metric_cards(df)

        st.write("Фрагмент данных")
        st.dataframe(df.head(30), use_container_width=True)

        st.write("Распределение целевого признака")
        if TARGET_COL in df.columns:
            st.bar_chart(df[TARGET_COL].value_counts())
        else:
            st.warning("Целевой признак не найден.")

    with tabs[1]:
        st.subheader("Сохранение данных в SQLite")
        st.write("Витрина данных сохраняется в локальную базу данных. Это нужно, чтобы система была не просто аналитическим скриптом, а небольшим информационным приложением.")

        if st.button("Сохранить подготовленные данные в БД"):
            save_to_sqlite(df)
            st.success(f"Данные сохранены в базу: {DB_PATH}")

        rows_count, columns = get_db_info()
        st.metric("Записей в таблице clients_dataset", rows_count)
        if columns:
            st.write("Поля таблицы")
            st.write(columns)

    with tabs[2]:
        st.subheader("Обучение модели классификации")

        test_size = st.slider("Доля тестовой выборки", 0.15, 0.40, 0.25, 0.05)

        st.markdown("### Сравнение результатов обучения")
        st.write("Этот блок обучает несколько алгоритмов на одной и той же выборке и показывает, какая модель лучше выявляет клиентов со снижением активности.")

        if st.button("Сравнить модели и выбрать лучшую"):
            with st.spinner("Обучаем несколько моделей и считаем метрики..."):
                comparison_df, best_bundle = compare_models(df, test_size)
                save_model_bundle(best_bundle)

            pretty_df = comparison_df.copy()
            metric_cols = ["Accuracy", "Precision", "Recall", "F1-score", "F1 weighted", "ROC-AUC"]
            for col in metric_cols:
                if col in pretty_df.columns:
                    pretty_df[col] = pretty_df[col].astype(float).round(3)

            st.dataframe(pretty_df, use_container_width=True)
            best_model_name = pretty_df.iloc[0]["Модель"]
            st.success(f"Лучшая модель по F1-score класса «Снизилась»: {best_model_name}. Она сохранена и будет использоваться на вкладках классификации и аналитики.")
            st.info("ROC-AUC оставлен в таблице как дополнительная метрика. Основной выбор делается по F1-score для класса «Снизилась», потому что системе важнее точно и полно выявлять клиентов с риском падения активности.")

        bundle = load_model_bundle()
        if bundle and bundle.get("metrics", {}).get("comparison_table"):
            st.write("Последнее сохраненное сравнение моделей")
            st.caption("Таблица отсортирована по F1-score для класса «Снизилась». ROC-AUC используется как дополнительный ориентир.")
            saved_comparison = pd.DataFrame(bundle["metrics"]["comparison_table"])
            for col in ["Accuracy", "Precision", "Recall", "F1-score", "F1 weighted", "ROC-AUC"]:
                if col in saved_comparison.columns:
                    saved_comparison[col] = saved_comparison[col].astype(float).round(3)
            st.dataframe(saved_comparison, use_container_width=True)

        st.markdown("### Ручное обучение выбранной модели")
        model_name = st.selectbox(
            "Алгоритм",
            ["Случайный лес", "Логистическая регрессия", "Градиентный бустинг", "K-ближайших соседей"]
        )

        if st.button("Обучить выбранную модель"):
            with st.spinner("Модель обучается..."):
                metrics = train_model(df, model_name, test_size)

            st.success("Модель обучена и сохранена.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
            c2.metric("F1 weighted", f"{metrics['f1_weighted']:.3f}")
            c3.metric("ROC-AUC", "—" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.3f}")

            st.write("Матрица ошибок")
            cm_df = pd.DataFrame(
                metrics["confusion_matrix"],
                index=[f"Факт: {c}" for c in metrics["classes"]],
                columns=[f"Прогноз: {c}" for c in metrics["classes"]]
            )
            st.dataframe(cm_df, use_container_width=True)

            st.write("Отчет по классификации")
            report_df = pd.DataFrame(metrics["classification_report"]).transpose()
            st.dataframe(report_df, use_container_width=True)

        bundle = load_model_bundle()
        if bundle:
            st.info(f"Сохраненная модель: {bundle['metrics']['model_name']}")

    with tabs[3]:
        st.subheader("Классификация клиентов")

        bundle = load_model_bundle()
        if bundle is None:
            st.warning("Сначала обучите модель на вкладке «Обучение модели».")
        else:
            model_name = bundle.get("metrics", {}).get("model_name", "сохраненная модель")
            st.success(f"Классификация выполняется выбранной ML-моделью: {model_name}")
            predictions = predict_for_clients(df)

            filter_class = st.selectbox(
                "Фильтр по предсказанному классу",
                ["Все"] + sorted(predictions["Предсказанный класс"].astype(str).unique().tolist())
            )
            view_df = predictions.copy()
            if filter_class != "Все":
                view_df = view_df[view_df["Предсказанный класс"].astype(str) == filter_class]

            view_df = prepare_predictions_for_business(view_df)
            important_cols = [
                ID_COL, "Фактический класс", "Предсказанный класс",
                "Вероятность снижения активности", "Уровень риска", "Бизнес-группа",
                "Прибыль", "Выручка_текущий_месяц", "Изменение_выручки", "Рекомендация"
            ]
            important_cols = [c for c in important_cols if c in view_df.columns]
            st.dataframe(view_df[important_cols], use_container_width=True)

            csv = view_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Скачать результат классификации CSV",
                data=csv,
                file_name="client_predictions.csv",
                mime="text/csv"
            )

    with tabs[4]:
        st.subheader("Управленческая аналитика")
        st.write("Цель этого экрана – показать не только факт классификации, а конкретные выводы: сколько клиентов требует внимания, где сосредоточена прибыль и какие действия нужны менеджеру.")

        analytics_df = add_business_features(df)
        bundle = load_model_bundle()

        show_ml_usage_explanation(bundle)

        if bundle is None:
            work_df = analytics_df.copy()
            class_col = TARGET_COL
            work_df["Фактический класс"] = work_df[class_col]
            work_df["Предсказанный класс"] = work_df[class_col]
            work_df["Вероятность снижения активности"] = np.where(work_df[class_col].astype(str).str.contains("Снизилась", na=False), 1.0, 0.0)
        else:
            predictions = predict_for_clients(analytics_df)
            work_df = predictions.merge(
                analytics_df.drop(columns=[TARGET_COL], errors="ignore"),
                on=ID_COL,
                how="left",
                suffixes=("", "_src")
            )
            class_col = "Предсказанный класс"

        work_df = prepare_predictions_for_business(work_df)

        show_prediction_audit_table(work_df)

        risk_mask = work_df[class_col].astype(str).str.contains("Снизилась", na=False)
        risk_count = int(risk_mask.sum())
        risk_share = risk_count / len(work_df) * 100 if len(work_df) else 0
        critical_count = int(work_df["Бизнес-группа"].astype(str).str.contains("Срочно удерживать", na=False).sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Всего клиентов", f"{len(work_df):,}".replace(",", " "))
        c2.metric("Клиентов в зоне риска", risk_count)
        c3.metric("Доля риска", f"{risk_share:.1f}%")
        c4.metric("Срочно удерживать", critical_count)

        show_business_conclusions(work_df, class_col)
        show_business_groups(work_df)

        st.subheader("Что отличает группы")
        compare_cols = [
            "Прибыль", "Выручка_текущий_месяц", "Выручка_предыдущий_месяц",
            "Изменение_выручки", "Темп_изменения_выручки_%", "Акционные_покупки",
            "Страниц_за_визит", "Ошибка_сервиса", "Неоплаченные_продукты_штук_квартал"
        ]
        compare_cols = [c for c in compare_cols if c in work_df.columns]
        if compare_cols:
            comparison = work_df.groupby("Бизнес-группа")[compare_cols].mean(numeric_only=True).round(2)
            st.dataframe(comparison, use_container_width=True)
            st.write("Эта таблица показывает, почему группы различаются: например, по выручке, прибыли, ошибкам сервиса, неоплаченным товарам и активности просмотра.")

        revenue_order = ["Выручка_препредыдущий_месяц", "Выручка_предыдущий_месяц", "Выручка_текущий_месяц"]
        revenue_order = [c for c in revenue_order if c in work_df.columns]
        if revenue_order:
            st.subheader("Динамика выручки по группам")
            revenue_by_group = work_df.groupby("Бизнес-группа")[revenue_order].mean(numeric_only=True).T.round(2)
            st.line_chart(revenue_by_group)
            st.write("График нужен для простого управленческого вывода: если у группы риска падает текущая выручка, менеджеру нужно работать с удержанием клиента до фактического ухода.")

        st.subheader("Кого обработать в первую очередь")
        priority_cols = [
            ID_COL, "Бизнес-группа", "Предсказанный класс", "Вероятность снижения активности",
            "Уровень риска", "Прибыль", "Выручка_текущий_месяц", "Изменение_выручки",
            "Неоплаченные_продукты_штук_квартал", "Ошибка_сервиса", "Рекомендация"
        ]
        priority_cols = [c for c in priority_cols if c in work_df.columns]
        priority_order = {"1. Срочно удерживать": 1, "2. Контроль активности": 2, "3. Развивать прибыльных": 3, "4. Поддерживать стабильных": 4}
        priority_df = work_df.copy()
        priority_df["_priority"] = priority_df["Бизнес-группа"].map(priority_order).fillna(9)
        priority_df = priority_df.sort_values(["_priority", "Вероятность снижения активности", "Прибыль"], ascending=[True, False, False])
        st.dataframe(priority_df[priority_cols].head(50), use_container_width=True)

        csv = priority_df.drop(columns=["_priority"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Скачать управленческий список клиентов CSV",
            data=csv,
            file_name="client_business_actions.csv",
            mime="text/csv"
        )


if __name__ == "__main__":
    main()
