import unittest

import numpy as np

from change_detection import ChangeDetector


class FakeBoxes:
    def __init__(self, xyxy, classes, confidences):
        self.xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        self.cls = np.asarray(classes, dtype=float)
        self.conf = np.asarray(confidences, dtype=float)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes
        self.names = {0: "sudden_increase", 1: "sudden_decrease"}


class FakeModel:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


class ChangeDetectorTests(unittest.TestCase):
    def test_detect_returns_sorted_structured_events(self):
        model = FakeModel(
            FakeResult(
                FakeBoxes(
                    [[450, 100, 510, 200], [275, 50, 335, 150]],
                    [1, 0],
                    [0.75, 0.9],
                )
            )
        )
        detector = ChangeDetector(model=model)

        result = detector.detect(np.linspace(0, 1, 101))

        self.assertTrue(result["detected"])
        self.assertEqual(result["count"], 2)
        self.assertEqual(
            [event["type"] for event in result["events"]],
            ["sudden_increase", "sudden_decrease"],
        )
        self.assertEqual(result["first_change"], result["events"][0])
        self.assertLess(result["events"][0]["index"], result["events"][1]["index"])
        self.assertEqual(model.calls[0]["source"].shape, (450, 610, 3))
        self.assertFalse(model.calls[0]["verbose"])

    def test_detect_reports_no_events(self):
        model = FakeModel(FakeResult(FakeBoxes([], [], [])))
        result = ChangeDetector(model=model).detect(np.array([0.0, 1.0]))

        self.assertEqual(
            result,
            {"detected": False, "count": 0, "first_change": None, "events": []},
        )

    def test_custom_x_values_are_returned(self):
        model = FakeModel(
            FakeResult(FakeBoxes([[275, 50, 335, 150]], [0], [0.9]))
        )
        result = ChangeDetector(model=model).detect(
            np.array([1.0, 2.0, 3.0]), x=np.array([10.0, 20.0, 30.0])
        )

        self.assertEqual(result["first_change"]["index"], 1)
        self.assertEqual(result["first_change"]["x"], 20.0)

    def test_rejects_invalid_signals(self):
        detector = ChangeDetector(model=FakeModel(FakeResult(FakeBoxes([], [], []))))

        with self.assertRaises(TypeError):
            detector.detect([1.0, 2.0])
        with self.assertRaises(ValueError):
            detector.detect(np.array([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            detector.detect(np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            detector.detect(np.array([1.0, 2.0]), x=np.array([1.0, 1.0]))


if __name__ == "__main__":
    unittest.main()

