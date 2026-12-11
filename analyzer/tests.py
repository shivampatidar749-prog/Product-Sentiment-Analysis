import json

from django.test import TestCase
from django.urls import reverse

from .ml_model import get_evaluation_summary, predict_sentiment


class SentimentPipelineTests(TestCase):
    def test_evaluation_summary_matches_dataset(self):
        summary = get_evaluation_summary()
        self.assertEqual(summary["total_reviews"], 150)
        self.assertEqual(
            summary["sentiment_distribution"],
            {"positive": 50, "negative": 50, "neutral": 50},
        )
        self.assertGreater(summary["accuracy"], 0)
        self.assertEqual(len(summary["confusion_matrix_rows"]), 3)

    def test_predict_sentiment_positive_review(self):
        result = predict_sentiment("The product is excellent and I love it.")
        self.assertEqual(result["sentiment"], "positive")
        self.assertEqual(result["sentiment_upper"], "POSITIVE")
        self.assertIn("positive", result["probabilities"])

    def test_predict_sentiment_rejects_blank_input(self):
        with self.assertRaises(ValueError):
            predict_sentiment("   ")


class SentimentViewsTests(TestCase):
    def test_home_get_renders_form_and_metrics(self):
        response = self.client.get(reverse("analyzer:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Product Sentiment Analyzer")
        self.assertContains(response, "Model Evaluation Summary")

    def test_home_post_valid_review_shows_prediction(self):
        response = self.client.post(
            reverse("analyzer:home"),
            {"review": "The battery takes hours to charge and loses power quickly"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'data-testid="prediction-result"')
        self.assertContains(response, "NEGATIVE")

    def test_home_post_blank_review_shows_validation_error(self):
        response = self.client.post(reverse("analyzer:home"), {"review": "   "})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Please enter a review.")

    def test_predict_api_json_success(self):
        response = self.client.post(
            reverse("analyzer:predict_api"),
            data=json.dumps({"review": "The product is excellent and I love it."}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["sentiment"], "positive")
        self.assertEqual(payload["sentiment_upper"], "POSITIVE")

    def test_predict_api_rejects_empty_and_invalid_json(self):
        empty_resp = self.client.post(
            reverse("analyzer:predict_api"),
            data=json.dumps({"review": ""}),
            content_type="application/json",
        )
        self.assertEqual(empty_resp.status_code, 400)

        bad_json_resp = self.client.post(
            reverse("analyzer:predict_api"),
            data="{invalid",
            content_type="application/json",
        )
        self.assertEqual(bad_json_resp.status_code, 400)
