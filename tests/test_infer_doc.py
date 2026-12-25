"""infer_doc: deletion sets, prompts and annotator handling (no model needed; a whitespace tokenizer stands in)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "whole_paper", "kaggle"))
from gqa.infer_doc import doc_view, drop_sets, gold_idx, is_unans, matched_control, refs  # noqa: E402


class Tok:
    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": s.split()}

    def apply_chat_template(self, msgs, **kw):
        return "\n".join(m["content"] for m in msgs)


ROW = {"id": "q", "dataset": "d", "doc_id": "D", "title": "The paper title", "question": "what does the paper use ?",
       "paragraphs": [{"title": "Intro", "text": "a " * n} for n in (5, 9, 5, 30, 8)] +
                     [{"title": "Figure/Table", "text": "c " * n} for n in (4, 6)],
       "annotations": [{"unanswerable": True, "answers": [], "evidence": []},
                       {"unanswerable": False, "answers": ["x", "y"], "evidence": [3, 1]}]}


class InferDocTest(unittest.TestCase):
    def test_annotators_are_not_merged(self):
        self.assertEqual(refs(ROW), ["Unanswerable", "x", "y"])
        self.assertEqual(gold_idx(ROW), [1, 3])
        self.assertTrue(is_unans("Unanswerable."))
        self.assertFalse(is_unans("not unanswerable"))

    def test_control_matches_kind_and_length(self):
        lens, kinds = [5, 9, 5, 30, 8, 4, 6], ["body"] * 5 + ["cap"] * 2
        self.assertEqual(matched_control([1], [3], range(7), lens, kinds), [4])
        self.assertEqual(matched_control([5], [], range(7), lens, kinds), [6])
        self.assertIsNone(matched_control([5, 6], [], range(7), lens, kinds))

    def test_controls_avoid_cited_and_gold(self):
        lens, kinds = [5, 9, 5, 30, 8, 4, 6], ["body"] * 5 + ["cap"] * 2
        s = drop_sets([1, 99], [3], list(range(7)), lens, kinds)      # 99: a paragraph number that does not exist
        self.assertEqual(s["cited"], [1])
        self.assertFalse(set(s["ctl_cited"]) & {1, 3})
        self.assertFalse(set(s["ctl_gold"]) & {1, 3})
        self.assertEqual(len(s["ctl_gold"]), len(s["gold"]))
        self.assertEqual(drop_sets([], [], list(range(7)), lens, kinds), {})

    def test_prompt_equals_training_prompt(self):
        v = doc_view(Tok(), ROW, 10000, 96, "paper")
        keep = v.kept(ROW["question"], "EA")
        self.assertEqual(keep, list(range(7)))
        self.assertEqual(v.prompt(ROW["question"], "EA", keep), v.build(ROW["question"], "EA")[0])

    def test_deletion_keeps_numbers_and_only_removes_targets(self):
        v = doc_view(Tok(), ROW, 10000, 96, "paper")
        keep = v.kept(ROW["question"], "EA")
        full, cut = (v.prompt(ROW["question"], "EA", keep, d).split("\n") for d in ((), (1, 3)))
        self.assertEqual([l for l in full if l not in cut], [v.lines[1], v.lines[3]])
        self.assertEqual([l for l in full if l in cut], cut)

    def test_noun_changes_only_the_template(self):
        v = doc_view(Tok(), ROW, 10000, 96, "document")
        p = v.prompt(ROW["question"], "EA", v.kept(ROW["question"], "EA"))
        self.assertIn("Document: The paper title", p)
        self.assertIn("Question: what does the paper use ?", p)
        self.assertIn("If the document does not answer the question", p)

    def test_truncation_uses_the_usual_rule(self):
        v = doc_view(Tok(), ROW, 160, 0, "paper")
        keep = v.kept(ROW["question"], "EA")
        self.assertTrue({5, 6} <= set(keep))
        self.assertLess(len(keep), 7)


if __name__ == "__main__":
    unittest.main()
