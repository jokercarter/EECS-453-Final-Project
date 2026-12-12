"""Small, dependency-free answer metrics and QASPER answer helpers."""

from collections import Counter
import string


_ARTICLES = {"a", "an", "the"}


def normalize_answer(s):
    """Apply the SQuAD v1.1 answer normalization."""
    text = s.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(word for word in text.split() if word not in _ARTICLES)


def tokens(s):
    return normalize_answer(s).split()


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred, gold):
    pred_tokens, gold_tokens = tokens(pred), tokens(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(pred, gold):
    pred_tokens, gold_tokens = tokens(pred), tokens(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    # The one-dimensional table keeps only the previous row of the LCS DP.
    dp = [0] * (len(gold_tokens) + 1)
    for pred_token in pred_tokens:
        diagonal = 0
        for j, gold_token in enumerate(gold_tokens, 1):
            old = dp[j]
            if pred_token == gold_token:
                dp[j] = diagonal + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            diagonal = old
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def max_over_refs(metric_fn, pred, refs):
    return max((metric_fn(pred, ref) for ref in refs), default=0.0)


def qasper_answer_string(ann):
    if ann.get("unanswerable"):
        return "Unanswerable"
    spans = ann.get("extractive_spans")
    if spans is not None and len(spans) > 0:
        return ", ".join(spans)
    free_form = ann.get("free_form_answer")
    if isinstance(free_form, str) and free_form:
        return free_form
    yes_no = ann.get("yes_no")
    if yes_no is not None:
        return "Yes" if yes_no else "No"
    return ""


def qasper_answer_type(ann):
    if ann.get("unanswerable"):
        return "none"
    spans = ann.get("extractive_spans")
    if spans is not None and len(spans) > 0:
        return "extractive"
    free_form = ann.get("free_form_answer")
    if isinstance(free_form, str) and free_form:
        return "abstractive"
    if ann.get("yes_no") is not None:
        return "boolean"
    return "none"


def mean(xs):
    total = 0.0
    count = 0
    for value in xs:
        total += value
        count += 1
    return total / count if count else 0.0
