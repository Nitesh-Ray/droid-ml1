# SMS Spam Detection (`ml-proj`)

An end-to-end SMS spam classification project with:
- **Zero-dependency pure-Python ML pipeline** (runs locally on **Termux / Android**)
- **Full ML + Deep Learning Jupyter Notebook** (`scikit-learn` + `PyTorch` + Hugging Face `datasets`, ready for **Google Colab / Kaggle**)
- **Optional SQLite & PostgreSQL schemas** to store messages, model metrics, and predictions

## Project Structure

```text
ml-proj/
├── data/
│   └── sms_spam.csv                  # Cached SMS Spam Collection dataset
├── db/
│   ├── sqlite_schema.sql             # SQLite schema
│   ├── postgres_schema.sql           # PostgreSQL schema
│   └── load_sqlite.py                # Loads data/sms_spam.csv into data/sms_spam.db
├── models/
│   └── nb_sms_spam.json              # Saved Multinomial Naive Bayes model
├── src/ml_proj/
│   ├── __init__.py
│   └── sms_spam_pure.py              # Pure-Python TF-IDF + 3 ML models
├── sms_spam_full_pipeline.ipynb      # Full ML/DL notebook (Hugging Face + sklearn + PyTorch)
├── pyproject.toml
└── README.md
```

## 1. Run Locally on Termux (No Extra Installs)

```bash
python3 src/ml_proj/sms_spam_pure.py
```

This downloads the dataset (if not cached), runs EDA, trains 3 models from scratch (`MultinomialNB`, `LogisticRegression`, `LinearSVM_Hinge`), evaluates them on a stratified test split, and saves `models/nb_sms_spam.json`.

### Latest Test Results (1,035 samples)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `MultinomialNB` | 0.9633 | 0.7925 | 0.9618 | 0.8690 |
| `LogisticRegression` | 0.9778 | 0.9355 | 0.8855 | 0.9098 |
| `LinearSVM_Hinge` | **0.9787** | 0.9291 | 0.9008 | **0.9147** |

## 2. Run the Full ML/DL Notebook (Google Colab / Kaggle)

1. Upload `sms_spam_full_pipeline.ipynb` to Google Colab or Kaggle Notebooks.
2. Install dependencies if needed:
   ```bash
   pip install datasets pandas numpy matplotlib seaborn scikit-learn torch joblib
   ```
3. Run all cells. It includes:
   - Hugging Face `sms_spam` dataset loading
   - Full EDA & feature engineering
   - 6 `scikit-learn` pipelines (`MultinomialNB`, `LogisticRegression`, `LinearSVC`, `RandomForest`, `GradientBoosting`, combined `ColumnTransformer`)
   - `GridSearchCV` hyperparameter tuning
   - 3 `PyTorch` deep learning models (`EmbeddingMLP`, `BiLSTM`, `TextCNN`)
   - Comparison plots, ROC curves, confusion matrix, error analysis, and saved models

> **Note:** On Termux/Android, `torch` and `hf-xet` (required by `datasets`) do not have compatible prebuilt wheels, so use the pure-Python script locally and Colab/Kaggle for the full notebook.

## 3. Database Setup (Optional)

### Option A: SQLite (built into Python)

```bash
python3 db/load_sqlite.py
```

This creates `data/sms_spam.db` using `db/sqlite_schema.sql` and imports `data/sms_spam.csv`.

Quick check with Python:

```bash
python3 -c "import sqlite3; c=sqlite3.connect('data/sms_spam.db'); print(c.execute('SELECT label, COUNT(*) FROM messages GROUP BY label').fetchall())"
```

### Option B: PostgreSQL

1. Create a database:
   ```bash
   createdb sms_spam
   ```
2. Apply the schema:
   ```bash
   psql -d sms_spam -f db/postgres_schema.sql
   ```
3. Import the CSV dataset:
   ```bash
   psql -d sms_spam -c "\copy messages (label, text) FROM 'data/sms_spam.csv' WITH (FORMAT csv, HEADER true);"
   ```
4. Verify:
   ```bash
   psql -d sms_spam -c "SELECT label, COUNT(*) FROM messages GROUP BY label;"
   ```
