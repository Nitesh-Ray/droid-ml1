"""Zero-dependency SMS Spam Classification pipeline in pure Python (Termux-friendly).

Downloads the SMS Spam Collection dataset directly (or uses cached data/sms_spam.csv),
performs EDA, builds a TF-IDF vectorizer from scratch, trains 3 ML models
(Multinomial Naive Bayes, Logistic Regression, Linear Hinge/SVM), evaluates them,
saves the best model, and runs sample inference.
"""

from collections import Counter
import csv
import io
import json
import math
import os
import random
import re
import string
import urllib.request
import zipfile

SEED = 42
DATA_DIR = "data"
MODELS_DIR = "models"
CSV_PATH = os.path.join(DATA_DIR, "sms_spam.csv")

# Public SMS Spam Collection zip (same underlying dataset as Hugging Face `sms_spam`)
DATASET_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]

STOP_WORDS = {
    "the", "to", "i", "a", "you", "and", "in", "is", "u", "for", "of", "my",
    "on", "me", "it", "your", "that", "are", "be", "have", "at", "or", "with",
    "this", "but", "so", "not", "if", "do", "as", "from", "all", "can", "will",
}


def download_dataset() -> list[tuple[int, str]]:
    """Download and cache the SMS spam dataset as (label, text) pairs."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(CSV_PATH):
        rows = []
        with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append((int(r["label"]), r["text"]))
        if rows:
            print(f"Loaded {len(rows)} rows from cache: {CSV_PATH}")
            return rows

    print("Downloading SMS Spam dataset...")
    data = None
    for url in DATASET_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = resp.read()
            break
        except Exception as exc:
            print(f"  Failed {url}: {exc}")

    if data is None:
        raise RuntimeError("Could not download dataset. Check your internet connection.")

    rows: list[tuple[int, str]] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        with zf.open("SMSSpamCollection") as f:
            for raw_line in f:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                label_str, text = parts
                label = 1 if label_str.strip().lower() == "spam" else 0
                rows.append((label, text))

    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {CSV_PATH}")
    return rows


def clean_and_tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"\d+", " <num> ", text)
    text = text.translate(str.maketrans("", "", string.punctuation.replace("<", "").replace(">", "")))
    return [tok for tok in text.split() if tok not in STOP_WORDS and len(tok) > 1]


def stratified_split(rows: list[tuple[int, str]], test_ratio: float = 0.2, seed: int = SEED):
    rng = random.Random(seed)
    ham = [r for r in rows if r[0] == 0]
    spam = [r for r in rows if r[0] == 1]
    rng.shuffle(ham)
    rng.shuffle(spam)

    h_cut = int(len(ham) * (1 - test_ratio))
    s_cut = int(len(spam) * (1 - test_ratio))

    train = ham[:h_cut] + spam[:s_cut]
    test = ham[h_cut:] + spam[s_cut:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def run_eda(rows: list[tuple[int, str]]) -> list[tuple[int, str]]:
    seen = set()
    deduped = []
    for label, text in rows:
        if text not in seen:
            seen.add(text)
            deduped.append((label, text))

    n_spam = sum(1 for y, _ in deduped if y == 1)
    n_ham = len(deduped) - n_spam
    print("\n=== EDA ===")
    print(f"Original rows: {len(rows)} | After deduplication: {len(deduped)}")
    print(f"HAM: {n_ham} ({n_ham/len(deduped):.2%}) | SPAM: {n_spam} ({n_spam/len(deduped):.2%})")

    for cls_name, cls_val in [("HAM", 0), ("SPAM", 1)]:
        lengths = [len(t) for y, t in deduped if y == cls_val]
        avg_len = sum(lengths) / max(len(lengths), 1)
        tokens = [tok for y, t in deduped if y == cls_val for tok in clean_and_tokenize(t)]
        print(f"  Avg {cls_name} char len: {avg_len:.1f} | Top 8 tokens: {Counter(tokens).most_common(8)}")

    return deduped


class TfidfVectorizerPure:
    def __init__(self, max_features: int = 3000, min_df: int = 2):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]):
        df = Counter()
        for t in texts:
            df.update(set(clean_and_tokenize(t)))
        filtered = [(w, c) for w, c in df.items() if c >= self.min_df]
        filtered.sort(key=lambda x: x[1], reverse=True)
        filtered = filtered[: self.max_features]

        n_docs = len(texts)
        self.vocab = {}
        self.idf = []
        for idx, (w, c) in enumerate(filtered):
            self.vocab[w] = idx
            self.idf.append(math.log((1 + n_docs) / (1 + c)) + 1.0)
        return self

    def transform_one(self, text: str) -> dict[int, float]:
        counts = Counter(clean_and_tokenize(text))
        vec: dict[int, float] = {}
        norm_sq = 0.0
        for w, cnt in counts.items():
            idx = self.vocab.get(w)
            if idx is not None:
                val = (1.0 + math.log(cnt)) * self.idf[idx]
                vec[idx] = val
                norm_sq += val * val
        if norm_sq > 0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in vec:
                vec[idx] *= inv_norm
        return vec

    def transform(self, texts: list[str]) -> list[dict[int, float]]:
        return [self.transform_one(t) for t in texts]


class MultinomialNBPure:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.log_prior = [0.0, 0.0]
        self.log_likelihood: list[dict[str, float]] = [{}, {}]
        self.default_ll = [0.0, 0.0]

    def fit(self, rows: list[tuple[int, str]]):
        class_counts = [0, 0]
        word_counts = [Counter(), Counter()]
        total_words = [0, 0]
        vocab = set()

        for y, text in rows:
            class_counts[y] += 1
            toks = clean_and_tokenize(text)
            word_counts[y].update(toks)
            total_words[y] += len(toks)
            vocab.update(toks)

        n = len(rows)
        v_size = len(vocab)
        for c in (0, 1):
            self.log_prior[c] = math.log(class_counts[c] / n)
            denom = total_words[c] + self.alpha * v_size
            self.default_ll[c] = math.log(self.alpha / denom)
            self.log_likelihood[c] = {
                w: math.log((cnt + self.alpha) / denom)
                for w, cnt in word_counts[c].items()
            }
        return self

    def predict_proba(self, text: str) -> float:
        toks = clean_and_tokenize(text)
        scores = [self.log_prior[0], self.log_prior[1]]
        for c in (0, 1):
            ll = self.log_likelihood[c]
            d = self.default_ll[c]
            scores[c] += sum(ll.get(t, d) for t in toks)
        m = max(scores)
        e0, e1 = math.exp(scores[0] - m), math.exp(scores[1] - m)
        return e1 / (e0 + e1)

    def predict(self, texts: list[str]) -> list[int]:
        return [1 if self.predict_proba(t) >= 0.5 else 0 for t in texts]


class LinearSGDPure:
    """Sparse linear classifier supporting 'logistic' and 'hinge' (SVM-like) losses."""

    def __init__(self, n_features: int, loss: str = "logistic", lr: float = 0.5, reg: float = 1e-4, epochs: int = 8):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss = loss
        self.lr = lr
        self.reg = reg
        self.epochs = epochs

    def _dot(self, vec: dict[int, float]) -> float:
        return self.bias + sum(self.weights[i] * v for i, v in vec.items())

    def fit(self, X: list[dict[int, float]], y: list[int]):
        rng = random.Random(SEED)
        indices = list(range(len(X)))
        for _ in range(self.epochs):
            rng.shuffle(indices)
            for idx in indices:
                xi = X[idx]
                yi = y[idx]
                z = self._dot(xi)
                if self.loss == "logistic":
                    # class-weighted slightly for spam recall
                    w_cls = 3.0 if yi == 1 else 1.0
                    z_clip = max(-20.0, min(20.0, z))
                    p = 1.0 / (1.0 + math.exp(-z_clip))
                    grad = w_cls * (p - yi)
                    for i, v in xi.items():
                        self.weights[i] -= self.lr * (grad * v + self.reg * self.weights[i])
                    self.bias -= self.lr * grad
                else:
                    # Hinge loss with y in {-1, +1}
                    t = 1.0 if yi == 1 else -1.0
                    if t * z < 1.0:
                        w_cls = 2.5 if yi == 1 else 1.0
                        for i, v in xi.items():
                            self.weights[i] -= self.lr * (-w_cls * t * v + self.reg * self.weights[i])
                        self.bias += self.lr * w_cls * t
                    else:
                        for i in xi:
                            self.weights[i] -= self.lr * self.reg * self.weights[i]
        return self

    def predict(self, X: list[dict[int, float]]) -> list[int]:
        return [1 if self._dot(x) >= 0.0 else 0 for x in X]


def evaluate(name: str, y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"{name:22s} | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | CM=[TN={tn}, FP={fp}, FN={fn}, TP={tp}]")
    return {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    rows = download_dataset()
    rows = run_eda(rows)
    train_rows, test_rows = stratified_split(rows, test_ratio=0.2, seed=SEED)
    print(f"\nSplit -> Train: {len(train_rows)} | Test: {len(test_rows)}")

    train_texts = [t for _, t in train_rows]
    train_y = [y for y, _ in train_rows]
    test_texts = [t for _, t in test_rows]
    test_y = [y for y, _ in test_rows]

    vec = TfidfVectorizerPure(max_features=3000, min_df=2).fit(train_texts)
    X_train = vec.transform(train_texts)
    X_test = vec.transform(test_texts)
    print(f"TF-IDF Vocab size: {len(vec.vocab)}\n")

    print("=== Model Evaluation (Test Set) ===")
    nb = MultinomialNBPure(alpha=0.5).fit(train_rows)
    evaluate("MultinomialNB", test_y, nb.predict(test_texts))

    lr_model = LinearSGDPure(len(vec.vocab), loss="logistic", lr=0.4, reg=1e-4, epochs=10).fit(X_train, train_y)
    evaluate("LogisticRegression", test_y, lr_model.predict(X_test))

    svm_model = LinearSGDPure(len(vec.vocab), loss="hinge", lr=0.2, reg=1e-4, epochs=10).fit(X_train, train_y)
    evaluate("LinearSVM_Hinge", test_y, svm_model.predict(X_test))

    model_path = os.path.join(MODELS_DIR, "nb_sms_spam.json")
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "alpha": nb.alpha,
                "log_prior": nb.log_prior,
                "default_ll": nb.default_ll,
                "log_likelihood": nb.log_likelihood,
            },
            f,
        )
    print(f"\nSaved Naive Bayes model to {model_path}")

    print("\n=== Sample Inference ===")
    samples = [
        "Hey, are we still meeting for lunch at 1pm today?",
        "URGENT! You have won a FREE £1000 cash prize! Call 09061234567 now to claim!",
        "Can you send me the notes from yesterday's lecture?",
    ]
    for s in samples:
        p = nb.predict_proba(s)
        label = "SPAM" if p >= 0.5 else "HAM"
        print(f"  [{label:4s} | p={p:.3f}] {s}")


if __name__ == "__main__":
    main()
