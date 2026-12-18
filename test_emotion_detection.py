import unittest
from unittest.mock import Mock, patch

from EmotionDetection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    def assert_dominant_emotion(self, text, expected_emotion):
        result = emotion_detector(text)
        self.assertEqual(result["dominant_emotion"], expected_emotion)

    def test_joy(self):
        self.assert_dominant_emotion("I am glad this happened", "joy")

    def test_anger(self):
        self.assert_dominant_emotion("I am really mad about this", "anger")

    def test_disgust(self):
        self.assert_dominant_emotion(
            "I feel disgusted just hearing about this",
            "disgust",
        )

    def test_sadness(self):
        self.assert_dominant_emotion("I am so sad about this", "sadness")

    def test_fear(self):
        self.assert_dominant_emotion(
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
