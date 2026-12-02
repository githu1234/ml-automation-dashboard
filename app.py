from __future__ import annotations

import json
import queue
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

st.set_page_config(page_title="ML Automation", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--ink:#172326;--muted:#748184;--teal:#087e79;--line:#e5ecea;--canvas:#f5f8f7}
html,body,.stApp{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--canvas)} .stMarkdown, .stMarkdown p, .stMarkdown li, label, h1,h2,h3{color:var(--ink);font-family:'DM Sans',sans-serif}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.035em}
h1{font-size:clamp(1.45rem, 5.4vw, 2.1rem)!important;white-space:normal;overflow-wrap:anywhere} section[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
.brand{font:700 1.1rem 'Space Grotesk';padding:8px 0}.eyebrow{font-size:.68rem;text-transform:uppercase;letter-spacing:.14em;font-weight:700;color:var(--teal)}
.hero{background:linear-gradient(115deg,#102d32,#146460);padding:24px 28px;border-radius:17px;color:white;margin:0 0 18px}
.hero h2{color:white!important;margin:5px 0;font-size:1.65rem}.hero p{color:#c9dcda;margin:0}
div[data-testid="stMetric"]{background:white;border:1px solid var(--line);padding:14px;border-radius:12px}
div.stButton>button[kind="primary"]{background:var(--teal);border-color:var(--teal);border-radius:9px}
div.stButton>button:not([kind="primary"]), div.stDownloadButton>button{background:#fff!important;color:#172326!important;border:1px solid #cbd8d5!important;border-radius:9px}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border-color:var(--line);border-radius:14px}
div[data-testid="stFileUploader"] section{background:#fff!important;border:1px dashed #a9c4c0!important;border-radius:12px;color:var(--ink)!important}
div[data-testid="stFileUploader"] section button{background:#087e79!important;color:#fff!important;border-color:#087e79!important}
div[data-testid="stAlert"]{background:#edf8f3!important;border:1px solid #b9dfcc!important;color:#174c35!important}
div[data-testid="stAlert"] p{color:#174c35!important}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#087e79!important;border-color:#087e79!important}
.hero h2{font-size:clamp(1.25rem, 4vw, 1.65rem)!important;overflow-wrap:anywhere}
.stProgress>div>div{background:var(--teal)}
</style>""", unsafe_allow_html=True)

STEPS = ["Upload Dataset", "EDA", "Data Cleaning", "Preprocessing", "Train-Test Split", "Model Selection", "Model Optimization", "Results & Download"]
if "data" not in st.session_state: st.session_state.data = None
if "job" not in st.session_state: st.session_state.job = None
if "result" not in st.session_state: st.session_state.result = None
if "completed" not in st.session_state: st.session_state.completed = set()
if "executor" not in st.session_state: st.session_state.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ml-work")
if st.session_state.job and "progress" not in st.session_state.job:
    st.session_state.job = None
if st.session_state.result is not None and "data" not in st.session_state.result:
    st.session_state.result = None


def make_pipeline(frame: pd.DataFrame, model_name: str, task: str, scale: bool):
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = frame.select_dtypes(exclude="number").columns.tolist()
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale: numeric_steps.append(("scale", StandardScaler()))
    transformers = []
    if numeric: transformers.append(("num", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop")
    if task == "Classification":
        model = LogisticRegression(max_iter=1000) if model_name == "Logistic Regression" else DecisionTreeClassifier(random_state=42) if model_name == "Decision Tree" else RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=-1)
    else:
        model = DecisionTreeRegressor(random_state=42) if model_name == "Decision Tree" else RandomForestRegressor(n_estimators=160, random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", prep), ("model", model)])


def suggest_problem_type(target: pd.Series):
    if pd.api.types.is_bool_dtype(target) or not pd.api.types.is_numeric_dtype(target):
        return "Classification", "This target contains categories or labels."
    distinct = target.nunique(dropna=True)
    if distinct <= 20:
        return "Classification", f"This numeric target has only {distinct} distinct values, which often indicates class labels."
    return "Regression", f"This numeric target has {distinct:,} distinct values, which often indicates a continuous value to predict."


def infer_target(frame: pd.DataFrame):
    preferred = {"target", "label", "class", "outcome", "result", "y", "default", "approved", "fraud", "churn", "survived", "diagnosis", "species"}
    normalized = {str(column).strip().lower().replace(" ", "_"): column for column in frame.columns}
    for candidate in preferred:
        if candidate in normalized:
            return normalized[candidate], "matched a common target-column name"
    for column in reversed(frame.columns):
        name = str(column).strip().lower().replace(" ", "_")
        if not name.endswith(("_id", "_key")) and name not in {"id", "index"}:
            return column, "used the last non-ID column as the likely target"
    return frame.columns[-1], "used the last column as the likely target"


def automatic_workflow(frame: pd.DataFrame, progress: queue.Queue):
    progress.put("Cleaning duplicate rows and target values")
    before = len(frame)
    cleaned = frame.drop_duplicates().copy()
    target, target_reason = infer_target(cleaned)
    cleaned = cleaned.dropna(subset=[target])
    if cleaned.empty: raise ValueError("The inferred target column has no usable values.")
    task, task_reason = suggest_problem_type(cleaned[target])
    if cleaned[target].nunique() < 2: raise ValueError(f"The inferred target '{target}' has only one distinct value.")
    features = cleaned.drop(columns=[target])
    if features.shape[1] == 0: raise ValueError("The dataset needs at least one feature column in addition to the target.")
    progress.put(f"Preprocessing features and splitting data · target: {target}")
    X, y = features, cleaned[target]
    test_count = max(1, int(round(len(cleaned) * .2)))
    stratify = y if task == "Classification" and y.value_counts().min() >= 2 and test_count >= y.nunique() else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=stratify)
    model_name = "Logistic Regression" if task == "Classification" and len(cleaned) >= 50000 else "Decision Tree"
    pipeline = make_pipeline(X, model_name, task, scale=True)
    progress.put(f"Training baseline {model_name}")
    pipeline.fit(X_train, y_train)
    progress.put("Optimizing model with GridSearchCV")
    if model_name == "Logistic Regression":
        grid = {"model__C": [.1, 1, 10]}
        scoring = "f1_weighted"
    else:
        grid = {"model__max_depth": [None, 12], "model__min_samples_split": [2, 10]}
        scoring = "f1_weighted" if task == "Classification" else "r2"
    min_class = int(y_train.value_counts().min()) if task == "Classification" else 3
    folds = min(3, min_class)
    if folds < 2: raise ValueError("There are too few examples per target class to run GridSearchCV.")
    search = GridSearchCV(pipeline, grid, cv=folds, scoring=scoring, n_jobs=1)
    search.fit(X_train, y_train)
    progress.put("Calculating final evaluation results")
    predictions = search.best_estimator_.predict(X_test)
    if task == "Classification":
        metrics = {"Accuracy": accuracy_score(y_test, predictions), "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0), "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0), "F1": f1_score(y_test, predictions, average="weighted", zero_division=0)}
    else:
        mse = mean_squared_error(y_test, predictions)
        metrics = {"R²": r2_score(y_test, predictions), "MAE": mean_absolute_error(y_test, predictions), "RMSE": mse ** .5}
    return {"data": cleaned, "pipeline": search.best_estimator_, "X_test": X_test, "y_test": y_test, "predictions": predictions, "target": target, "target_reason": target_reason, "task_reason": task_reason, "task": task, "name": model_name, "metrics": metrics, "best_params": search.best_params_, "cv_score": float(search.best_score_), "rows_removed": before - len(cleaned)}


def launch_job(label, function, *args):
    progress = queue.Queue()
    st.session_state.job_error = None
    st.session_state.job = {"label": label, "future": st.session_state.executor.submit(function, *args, progress), "progress": progress, "stage": label}


def render_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


with st.sidebar:
    st.markdown("<div class='eyebrow'>ML WORKSPACE</div><div class='brand'>◈ ML Automation</div>", unsafe_allow_html=True)
    st.caption("Machine learning workflow")
    st.divider()
    for index, label in enumerate(STEPS):
        completed = label in st.session_state.completed
        icon = "✓" if completed else f"{index + 1}."
        st.markdown(f"**{icon} {label}**" if completed else f"{icon}  {label}")
        if not completed:
            st.caption({"EDA":"View insights", "Data Cleaning":"Handle missing values", "Preprocessing":"Encode & scale", "Train-Test Split":"Set test size", "Model Selection":"Choose algorithm", "Model Optimization":"Tune hyperparameters", "Results & Download":"Metrics & export"}.get(label, "Upload a CSV dataset"))
    st.divider()
    if st.session_state.data is not None:
        st.caption(f"{len(st.session_state.data):,} rows · {st.session_state.data.shape[1]} columns")

st.markdown("<div class='eyebrow'>MACHINE LEARNING WORKSPACE</div>", unsafe_allow_html=True)
st.title("ML Automation Dashboard")
st.caption("Upload once. Cleaning, preprocessing, model training, optimization, and evaluation run automatically.")

upload_col, status_col = st.columns([1.2, 1], gap="large")
with upload_col:
    uploaded = st.file_uploader("Upload your dataset", type=["csv"], help="Drag and drop a CSV file or browse your device")
if uploaded:
    try:
        if st.session_state.get("loaded_file") != (uploaded.name, uploaded.size):
            st.session_state.data = pd.read_csv(uploaded)
            st.session_state.loaded_file = (uploaded.name, uploaded.size)
            st.session_state.result = None
            st.session_state.completed = {"Upload Dataset"}
            st.session_state.job_error = None
    except Exception as error:
        st.error(f"Could not read this CSV: {error}")

if st.session_state.data is not None and st.session_state.result is None and st.session_state.job is None and not st.session_state.get("job_error"):
    launch_job("Automatic ML workflow", automatic_workflow, st.session_state.data.copy())

data = st.session_state.data
with status_col:
    if data is None:
        st.info("Choose a CSV file to begin.")
    else:
        job = st.session_state.job
        if job and not job["future"].done(): st.info(f"Dataset loaded · {job.get('stage', job['label'])}")
        else: st.success(f"Dataset loaded successfully · {st.session_state.loaded_file[0]}")
        st.caption(f"Rows: {len(data):,}  |  Columns: {data.shape[1]}")

if data is None:
    st.markdown("<div class='hero'><div class='eyebrow' style='color:#a9d7d0'>YOUR WORKFLOW, IN ONE PLACE</div><h2>From dataset to model results.</h2><p>Upload a CSV dataset to explore its contents and start the machine learning workflow.</p></div>", unsafe_allow_html=True)
    st.stop()

numeric_columns = data.select_dtypes(include="number").columns.tolist()
categorical_columns = data.select_dtypes(exclude="number").columns.tolist()
overview, exploration = st.columns([1, 1.35], gap="large")
with overview:
    with st.container(border=True):
        st.subheader("▤  Data Overview")
        preview_tab, stats_tab, missing_tab = st.tabs(["Preview", "Statistics", "Missing Values"])
        with preview_tab: st.dataframe(data.head(8), use_container_width=True, hide_index=True)
        with stats_tab: st.dataframe(data.describe(include="all").T, use_container_width=True)
        with missing_tab:
            missing = data.isna().sum().rename("Missing values").to_frame()
            missing["Missing %"] = (data.isna().mean() * 100).round(1)
            st.dataframe(missing, use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", f"{len(data):,}"); m2.metric("Features", f"{data.shape[1]:,}"); m3.metric("Duplicates", f"{data.duplicated().sum():,}")

with exploration:
    with st.container(border=True):
        st.subheader("◈  Exploratory Data Analysis")
        eda_tabs = st.tabs(["Feature Distribution", "Relationship", "Category"])
        with eda_tabs[0]:
            if numeric_columns:
                feature = st.selectbox("Numeric feature", numeric_columns, key="eda_numeric")
                fig, ax = plt.subplots(figsize=(8, 3.5)); sns.histplot(data[feature].dropna(), kde=True, ax=ax, color="#3984df"); ax.set_title(f"{feature} distribution"); render_chart(fig)
            else: st.info("No numeric features are available to chart.")
        with eda_tabs[1]:
            if len(numeric_columns) >= 2:
                x_feature, y_feature = st.columns(2)
                x = x_feature.selectbox("X axis", numeric_columns, index=0, key="eda_x")
                y = y_feature.selectbox("Y axis", numeric_columns, index=1, key="eda_y")
                fig, ax = plt.subplots(figsize=(8, 3.5)); sns.scatterplot(data=data, x=x, y=y, alpha=.65, color="#3984df", ax=ax); render_chart(fig)
            elif numeric_columns: st.info("Add another numeric feature to compare relationships.")
            else: st.info("No numeric features are available to compare.")
        with eda_tabs[2]:
            if categorical_columns:
                feature = st.selectbox("Category", categorical_columns, key="eda_category")
                counts = data[feature].fillna("Missing").astype(str).value_counts().head(12)
                fig, ax = plt.subplots(figsize=(8, 3.5)); counts.sort_values().plot.barh(ax=ax, color="#f5a623"); ax.set_xlabel("Rows"); render_chart(fig)
            else: st.info("No categorical features are available to chart.")
st.session_state.completed.add("EDA")

st.markdown("### Automated workflow")
result = st.session_state.result
if result is None:
    job = st.session_state.job
    if job and not job["future"].done():
        st.info(f"{job.get('stage', job['label'])} · running in the background")
        st.progress(.35)
    elif st.session_state.get("job_error"):
        st.error(f"Automatic workflow could not finish: {st.session_state.job_error}")
    else:
        st.info("Upload a CSV and the app will clean, preprocess, split, train, optimize, and evaluate automatically.")
else:
    st.session_state.completed.update(STEPS)
    summary_cols = st.columns(4)
    summary_cols[0].metric("Target", str(result["target"]))
    summary_cols[1].metric("Problem type", result["task"])
    summary_cols[2].metric("Selected model", result["name"])
    summary_cols[3].metric("Rows cleaned", f"{result['rows_removed']:,}")
    st.caption(f"Target selection: {result['target_reason']}. {result['task_reason']} Features are imputed, categorical values are one-hot encoded, and numeric values are scaled within the training pipeline.")
    st.subheader("Results Summary")
    metric_cols = st.columns(len(result["metrics"]))
    for column, (name, value) in zip(metric_cols, result["metrics"].items()): column.metric(name, f"{value:.3f}")
    st.caption(f"GridSearchCV best score: {result['cv_score']:.3f} · Parameters: {result['best_params']}")
    if result["task"] == "Classification":
        chart_col, report_col = st.columns([1, 1.2])
        with chart_col:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4)); ConfusionMatrixDisplay.from_predictions(result["y_test"], result["predictions"], ax=ax, cmap="Blues", xticks_rotation=45); render_chart(fig)
        with report_col:
            st.subheader("Classification Report")
            st.dataframe(pd.DataFrame(classification_report(result["y_test"], result["predictions"], output_dict=True, zero_division=0)).T, use_container_width=True)
    else:
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(result["y_test"], result["predictions"], alpha=.6, color="#3984df"); ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); render_chart(fig)
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "dataset_shape": list(data.shape), "target": result["target"], "problem_type": result["task"], "model": result["name"], "metrics": result["metrics"], "best_parameters": result["best_params"], "cv_score": result["cv_score"]}
    export_col, report_col = st.columns(2)
    export_col.download_button("Export cleaned dataset (CSV)", result["data"].to_csv(index=False), file_name="cleaned_dataset.csv", mime="text/csv", use_container_width=True)
    report_col.download_button("Download model report (JSON)", json.dumps(report, indent=2), file_name="ml_report.json", mime="application/json", use_container_width=True)


@st.fragment(run_every="1s")
def background_status():
    job = st.session_state.job
    if not job: return
    future: Future = job["future"]
    try:
        while True: job["stage"] = job["progress"].get_nowait()
    except queue.Empty:
        pass
    if not future.done():
        st.info(f"⏳ {job['stage']} · running in the background")
        return
    try:
        result = future.result()
        st.session_state.data = result["data"]
        st.session_state.result = result
        st.session_state.completed.update(STEPS)
    except Exception as error:
        st.session_state.job_error = str(error)
    st.session_state.job = None
    st.rerun(scope="app")


background_status()
if st.session_state.result is not None: st.session_state.completed.add("Results & Download")
