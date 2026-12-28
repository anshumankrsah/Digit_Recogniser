import unittest
from digit_baseline import evaluate


class DigitBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.report = evaluate()

    def test_split(self):
        self.assertEqual(self.report["train_samples"] + self.report["test_samples"], 1797)
        self.assertEqual(self.report["test_samples"], 360)

    def test_classes_and_matrix(self):
        matrix = self.report["confusion_matrix"]
        self.assertEqual(len(matrix), 10)
        self.assertTrue(all(len(row) == 10 for row in matrix))
        self.assertEqual(sum(map(sum, matrix)), self.report["test_samples"])

    def test_accuracy_range(self):
        self.assertGreater(self.report["accuracy"], 0.90)
        self.assertLessEqual(self.report["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
