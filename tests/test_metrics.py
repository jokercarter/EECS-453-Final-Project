import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics import (
    exact_match,
    max_over_refs,
    qasper_answer_string,
    qasper_answer_type,
    rouge_l,
    token_f1,
    normalize_answer,
)


assert normalize_answer("The  Cat!") == "cat"
assert exact_match("the George Eliot.", "george eliot") == 1.0
assert abs(token_f1("red big apple", "big red fruit") - 2 / 3) < 1e-12
assert token_f1("", "") == 1.0
assert token_f1("x", "") == 0.0
assert rouge_l("", "") == 1.0
assert rouge_l("x", "") == 0.0
assert abs(rouge_l("x y z w", "x z w q") - 0.75) < 1e-12
assert max_over_refs(exact_match, "cat", ["dog", "the cat"]) == 1.0

assert qasper_answer_string({"unanswerable": True}) == "Unanswerable"
assert qasper_answer_type({"unanswerable": True}) == "none"
extractive = {"extractive_spans": ["a b", "c"]}
assert qasper_answer_string(extractive) == "a b, c"
assert qasper_answer_type(extractive) == "extractive"
assert qasper_answer_string({"free_form_answer": "because"}) == "because"
assert qasper_answer_type({"free_form_answer": "because"}) == "abstractive"
assert qasper_answer_string({"yes_no": True}) == "Yes"
assert qasper_answer_type({"yes_no": False}) == "boolean"

print("ALL TESTS PASSED")
