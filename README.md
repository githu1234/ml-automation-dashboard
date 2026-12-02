# ML Automation Dashboard

A Streamlit application that takes a CSV dataset through an automated machine learning workflow. Upload a dataset to review its contents, explore the data, clean and preprocess features, split the data, compare a baseline model, tune it with GridSearchCV, and download evaluation results.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Create an app from this repository with `app.py` as the entry point. The required packages are listed in `requirements.txt`.

Datasets are supplied by each app user at runtime; no sample or uploaded dataset is included in this repository.
