import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from classifier_data import Sample, deduplicate, download, email_body
from classifier_eval import embeddings, low_fpr_threshold, make_model, projected, score_metrics


class ClassifierEvaluationTest(unittest.TestCase):
    def test_download_rejects_short_response_without_caching_it(self):
        url = "https://example.test/corpus.zip"
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            short = io.BytesIO(b"abc")
            short.headers = {"Content-Length": "5"}
            with patch("classifier_data.urlopen", return_value=short), self.assertRaisesRegex(
                OSError, "expected 5 bytes, got 3",
            ):
                download(cache, url)
            self.assertEqual(list(cache.iterdir()), [])
            complete = io.BytesIO(b"abcde")
            complete.headers = {"Content-Length": "5"}
            with patch("classifier_data.urlopen", return_value=complete):
                self.assertEqual(download(cache, url).read_bytes(), b"abcde")

    def test_threshold_excludes_tied_negatives_in_both_precisions(self):
        labels = np.array([1, 0, 0, 0])
        scores = np.array([3, 2, 2, 1])
        threshold = low_fpr_threshold(labels, scores, 0.34)
        for dtype in (np.float32, np.float64):
            self.assertEqual(score_metrics(labels, scores.astype(dtype), threshold)["fp"], 0)
            self.assertEqual(score_metrics(labels, scores.astype(dtype), threshold)["tp"], 1)

    def test_interrupted_embedding_write_leaves_no_cache(self):
        class Embedder:
            def encode(self, texts, **kwargs):
                return np.zeros((len(texts), 384), dtype=np.float32)

        def interrupted(out, *_args, **_kwargs):
            out.write(b"\x93NUMPY")
            raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch("classifier_eval.np.save", side_effect=interrupted), self.assertRaisesRegex(
                OSError, "interrupted",
            ):
                embeddings(Embedder(), ["message"], cache, 32)
            self.assertEqual(list(cache.iterdir()), [])
            vectors = embeddings(Embedder(), ["message"], cache, 32)
            with patch.object(Embedder, "encode", side_effect=AssertionError("cache was not reused")):
                np.testing.assert_array_equal(embeddings(Embedder(), ["message"], cache, 32), vectors)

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

    def test_html_body_is_visible_without_closing_head(self):
        body = email_body(b"Content-Type: text/html\r\n\r\n"
                          b"<head><title>ignored</title><body><p>body text</p></body>")
        self.assertEqual(body.strip(), "body text")

    def test_blank_plain_part_falls_back_to_html(self):
        message = (b"Content-Type: multipart/alternative; boundary=x\r\n\r\n"
                   b"--x\r\nContent-Type: text/plain\r\n\r\n%s\r\n"
                   b"--x\r\nContent-Type: text/html\r\n\r\n<p>HTML body</p>\r\n--x--\r\n")
        self.assertEqual(email_body(message % b"  ").strip(), "HTML body")
        self.assertEqual(email_body(message % b"plain body"), "plain body")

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
