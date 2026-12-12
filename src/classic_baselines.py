"""Non-neural OpenBookQA baselines with pairwise TF-IDF features."""

import json
import os

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


DATA = os.environ.get("GQA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")).replace("\\", "/") + "/data"   # see common.py
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(PROJECT, "results", "classic_obqa.json")
C_GRID = (0.01, 0.1, 1, 10)
VEC_KW = dict(lowercase=True, stop_words="english", sublinear_tf=True,
              ngram_range=(1, 2), min_df=2)


def load_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pairs(rows):
    return [f"{row['question']} {option}" for row in rows for option in row["options"]]


def options(rows):
    return [option for row in rows for option in row["options"]]


def questions(rows):
    return [row["question"] for row in rows for _ in row["options"]]


def labels(rows):
    return [int(i == row["answer_idx"]) for row in rows for i in range(4)]


def accuracy(scores, rows):
    pred = np.asarray(scores).reshape(-1, 4).argmax(axis=1)
    gold = np.asarray([row["answer_idx"] for row in rows])
    return float(np.mean(pred == gold))


def ir_scores(texts, vectorizer, facts, chunk_size=512):
    values = []
    for start in range(0, len(texts), chunk_size):
        pair_matrix = vectorizer.transform(texts[start:start + chunk_size])
        similarities = pair_matrix @ facts.T
        max_values = similarities.max(axis=1)
        if hasattr(max_values, "toarray"):
            max_values = max_values.toarray()
        values.extend(np.asarray(max_values).ravel())
    return np.asarray(values, dtype=float)


def make_features(rows, vec_a, vec_b, fact_vectorizer=None, fact_matrix=None):
    pair_text = pairs(rows)
    option_text = options(rows)
    question_text = questions(rows)
    a_pair = vec_a.transform(pair_text)
    a_option = vec_a.transform(option_text)
    overlap = vec_a.transform(question_text).multiply(a_option)
    base = hstack((a_pair, vec_b.transform(option_text), overlap), format="csr")
    if fact_vectorizer is None:
        return base, None
    scores = ir_scores(pair_text, fact_vectorizer, fact_matrix)
    question_means = np.repeat(scores.reshape(-1, 4).mean(axis=1), 4)
    fact_columns = csr_matrix(np.column_stack((scores, scores - question_means)))
    return hstack((base, fact_columns), format="csr"), scores


def fit_and_score(model_class, x_train, y_train, x_dev, dev_rows, x_test, test_rows):
    best = None
    for c in C_GRID:
        model = model_class(C=c, max_iter=2000)
        model.fit(x_train, y_train)
        if hasattr(model, "predict_proba"):
            dev_scores = model.predict_proba(x_dev)[:, 1]
        else:
            dev_scores = model.decision_function(x_dev)
        dev_acc = accuracy(dev_scores, dev_rows)
        if best is None or dev_acc > best[0]:
            best = (dev_acc, c, model)
    model = best[2]
    if hasattr(model, "predict_proba"):
        test_scores = model.predict_proba(x_test)[:, 1]
    else:
        test_scores = model.decision_function(x_test)
    return {"dev_acc": best[0], "test_acc": accuracy(test_scores, test_rows), "C": best[1]}


def main():
    train = load_jsonl(os.path.join(DATA, "obqa_train.jsonl"))
    dev = load_jsonl(os.path.join(DATA, "obqa_dev.jsonl"))
    test = load_jsonl(os.path.join(DATA, "obqa_test.jsonl"))
    corpus = load_jsonl(os.path.join(DATA, "obqa_corpus.jsonl"))
    fact_vectorizer = TfidfVectorizer(lowercase=True, stop_words="english",
                                      sublinear_tf=True, ngram_range=(1, 2))
    fact_matrix = fact_vectorizer.fit_transform(row["text"] for row in corpus)
    train_pairs, dev_pairs, test_pairs = pairs(train), pairs(dev), pairs(test)
    ir_dev = ir_scores(dev_pairs, fact_vectorizer, fact_matrix)
    ir_test = ir_scores(test_pairs, fact_vectorizer, fact_matrix)
    results = {
        "random": {"dev_acc": 0.25, "test_acc": 0.25, "C": None},
        "ir_fact": {"dev_acc": accuracy(ir_dev, dev), "test_acc": accuracy(ir_test, test), "C": None},
    }

    vec_a = TfidfVectorizer(**VEC_KW).fit(train_pairs)
    vec_b = TfidfVectorizer(**VEC_KW).fit(options(train))
    x_train, _ = make_features(train, vec_a, vec_b)
    x_dev, _ = make_features(dev, vec_a, vec_b)
    x_test, _ = make_features(test, vec_a, vec_b)
    x_train_f, _ = make_features(train, vec_a, vec_b, fact_vectorizer, fact_matrix)
    x_dev_f, _ = make_features(dev, vec_a, vec_b, fact_vectorizer, fact_matrix)
    x_test_f, _ = make_features(test, vec_a, vec_b, fact_vectorizer, fact_matrix)
    y_train = labels(train)
    results["lr"] = fit_and_score(LogisticRegression, x_train_f, y_train, x_dev_f, dev, x_test_f, test)
    results["svm"] = fit_and_score(LinearSVC, x_train_f, y_train, x_dev_f, dev, x_test_f, test)
    results["lr_nofacts"] = fit_and_score(LogisticRegression, x_train, y_train, x_dev, dev, x_test, test)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    print("name\tdev_acc\ttest_acc\tC")
    for name, row in results.items():
        print(f"{name}\t{row['dev_acc']:.4f}\t{row['test_acc']:.4f}\t{row['C']}")


if __name__ == "__main__":
    main()
