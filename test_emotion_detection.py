import json
import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    def run_emotion_test(self, text, dominant_emotion):
        emotions = {
            "anger": 0.1,
            "disgust": 0.1,
            "fear": 0.1,
            "joy": 0.1,
            "sadness": 0.1,
        }
        emotions[dominant_emotion] = 0.9

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = json.dumps({
            "emotionPredictions": [{"emotion": emotions}]
        })

        with patch(
            "EmotionDetection.emotion_detection.requests.post",
            return_value=mock_response,
        ):
            result = emotion_detector(text)

        self.assertEqual(result["dominant_emotion"], dominant_emotion)

    def test_joy(self):
        self.run_emotion_test("I am glad this happened", "joy")

    def test_anger(self):
        self.run_emotion_test("I am really mad about this", "anger")

    def test_disgust(self):
        self.run_emotion_test(
            "I feel disgusted just hearing about this",
            "disgust",
        )

    def test_sadness(self):
        self.run_emotion_test("I am so sad about this", "sadness")

    def test_fear(self):
        self.run_emotion_test(
            "I am really afraid that this will happen",
            "fear",
        )

    def test_bad_request_returns_none_for_every_emotion(self):
        mock_response = Mock(status_code=400)

        with patch(
            "EmotionDetection.emotion_detection.requests.post",
            return_value=mock_response,
        ):
            result = emotion_detector("")

        self.assertEqual(
            result,
            {
                "anger": None,
                "disgust": None,
                "fear": None,
                "joy": None,
                "sadness": None,
                "dominant_emotion": None,
            },
        )


if __name__ == "__main__":
    unittest.main()
