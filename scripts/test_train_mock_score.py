import unittest

from classifier_data import Sample
from train_mock_score import deduplicate_by_channel


class MockScoreTrainingTest(unittest.TestCase):
    def test_conflicts_are_scoped_to_the_model_channel(self):
        email = Sample("phishing", 0, "Cross-channel text")
        sms = Sample("sms", 1, "Cross-channel text")
        samples = [
            email,
            sms,
            Sample("spamassassin", 0, "Conflicting email text"),
            Sample("phishing", 1, "Conflicting email text"),
        ]

        self.assertEqual(deduplicate_by_channel(samples), {"email": [email], "sms": [sms]})
