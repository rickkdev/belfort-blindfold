import unittest

import numpy as np
import torch

from classifier_data import Sample, deduplicate, email_body
from classifier_eval import low_fpr_threshold, make_model, projected, score_metrics


class ClassifierEvaluationTest(unittest.TestCase):
    def test_threshold_excludes_tied_negatives_in_both_precisions(self):
        labels = np.array([1, 0, 0, 0])
        scores = np.array([3, 2, 2, 1])
        threshold = low_fpr_threshold(labels, scores, 0.34)
        for dtype in (np.float32, np.float64):
            self.assertEqual(score_metrics(labels, scores.astype(dtype), threshold)["fp"], 0)
            self.assertEqual(score_metrics(labels, scores.astype(dtype), threshold)["tp"], 1)

    def test_dedup_groups_model_visible_text_and_drops_disagreement(self):
        def tokenizer(texts, max_length, **_):
            return {"input_ids": [list(text.lower().split()[:max_length]) for text in texts]}

        samples = [
            Sample("sms", 0, "first original"),
            Sample("phishing", 0, "First duplicate"),
            Sample("sms", 1, "conflicting one"),
            Sample("phishing", 0, "conflicting two"),
            Sample("sms", 0, "  "),
        ]
        retained, counts = deduplicate(samples, tokenizer, max_tokens=1)
        self.assertEqual(retained, samples[:1])
        self.assertEqual(counts["phishing"]["duplicate"], 1)
        self.assertEqual(counts["sms"]["conflicting"], 1)
        self.assertEqual(counts["phishing"]["conflicting"], 1)
        self.assertEqual(counts["sms"]["blank"], 1)

    def test_email_parser_excludes_header_and_html_link_target(self):
        body = email_body(b"Subject: test header\r\nContent-Type: text/html\r\n\r\n"
                          b'<a href="https://example.test/hidden">visible</a><script>hidden</script>')
        self.assertEqual(body.strip(), "visible")

    def test_projection_and_models_keep_fixed_float_input(self):
        vectors = np.random.default_rng(5).normal(size=(5, 384)).astype(np.float32)
        for dimensions in (384, 128, 64):
            features = projected(vectors, dimensions)
            self.assertEqual(features.shape, (5, dimensions))
            self.assertEqual(features.dtype, np.float32)
            np.testing.assert_array_equal(features, projected(vectors, dimensions))
            for kind in ("linear", "square"):
                self.assertEqual(make_model(kind, dimensions)(torch.from_numpy(features)).shape, (5, 1))


if __name__ == "__main__":
    unittest.main()
