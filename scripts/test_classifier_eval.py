import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from classifier_data import Sample, deduplicate, download, email_body
from classifier_eval import (
    embeddings,
    low_fpr_threshold,
    main,
    make_model,
    measure,
    projected,
    score_metrics,
    split_samples,
)


class ClassifierEvaluationTest(unittest.TestCase):
    def test_email_test_size_reserves_stratified_email_and_preserves_sms_partitions(self):
        sources = np.repeat(["spamassassin", "spamassassin", "phishing", "phishing", "sms", "sms"],
                            [40, 20, 30, 10, 40, 20])
        labels = np.repeat([0, 1, 0, 1, 0, 1], [40, 20, 30, 10, 40, 20])
        splits = split_samples(labels, sources, email_test_size=60)
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(len(labels)))
        for rows, default, counts in zip(
            splits, split_samples(labels, sources), ([12, 6, 9, 3], [4, 2, 3, 1], [24, 12, 18, 6]),
            strict=True,
        ):
            self.assertEqual(
                [int(np.sum((sources[rows] == source) & (labels[rows] == label)))
                 for source in ("spamassassin", "phishing") for label in (0, 1)],
                counts,
            )
            np.testing.assert_array_equal(
                rows[sources[rows] == "sms"], default[sources[default] == "sms"],
            )

    def test_email_test_size_handles_missing_sms_and_rejects_invalid_holdout(self):
        labels = np.tile([0, 1], 20)
        sources = np.full(labels.size, "phishing")
        self.assertEqual([len(rows) for rows in split_samples(labels, sources, 20)], [15, 5, 20])
        for size, error in (
            (0, "Email test size"), (40, "Email test size"), (1, "Cannot stratify"),
        ):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, error):
                split_samples(labels, sources, size)
        with self.assertRaisesRegex(ValueError, "0 emails"):
            split_samples(labels, np.full(labels.size, "sms"), 10)

    def test_cli_passes_email_test_size(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            argv = ["classifier_eval.py", "--output", directory, "--email-test-size", "20"]
            with (
                patch.object(sys, "argv", argv),
                patch("classifier_eval.evaluate", return_value={}) as evaluate,
                patch("classifier_eval.torch.set_num_threads"),
            ):
                main()
            evaluate.assert_called_once_with(output, 32, 20)

    def test_borderline_counts_use_float32_email_logits_and_calibrated_thresholds(self):
        sources = np.repeat(["spamassassin", "phishing", "sms"], 4)
        labels = np.tile([0, 1], 6)
        calibration = np.array([0, 1, 4, 5, 8, 9])
        test = np.array([2, 3, 6, 7, 10, 11])
        reference = np.tile([0, 1, -1, 1], 3)
        fp32 = np.array([0, 1, 5e-6, -5e-5, 0, 1, -1, 1, 0, 1, -1, 1], dtype=np.float32)
        report = measure(
            labels, sources, calibration, test, reference, {"fp32": fp32}, count_borderline=True,
        )
        for cap in ("0.001", "0.01"):
            expected_counts = {"email": (1, 2), "spamassassin": (1, 2), "phishing": (0, 0)}
            for name, expected in expected_counts.items():
                metrics = report["test"]["fp32"][name]["operating_points"][cap]
                self.assertEqual(
                    (metrics["borderline_7_65e_6"], metrics["borderline_1e_4"]), expected,
                )
            for variant, name in (("reference", "email"), ("fp32", "sms")):
                metrics = report["test"][variant][name]["operating_points"][cap]
                self.assertNotIn("borderline_1e_4", metrics)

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
