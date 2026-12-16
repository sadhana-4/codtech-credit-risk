import unittest
import pandas as pd
from model import CASES, DATA, FEATURES, TARGET, estimate, run_model


class CreditModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.metrics, cls.matrix = run_model()

    def test_data_schema_and_count(self):
        data = pd.read_csv(DATA)
        self.assertEqual(list(data.columns), FEATURES + [TARGET])
        self.assertEqual(data.shape, (30000, 5))
        self.assertEqual(set(data[TARGET]), {0, 1})
        self.assertFalse(data.isna().any().any())

    def test_held_out_evaluation(self):
        self.assertEqual(self.matrix.sum(), 6000)
        self.assertEqual(self.metrics["Majority baseline"]["ROC-AUC"], 0.50)
        self.assertGreater(self.metrics["Logistic regression"]["ROC-AUC"], 0.60)

    def test_two_example_scores(self):
        first, second = [estimate(self.model, values) for values in CASES.values()]
        self.assertTrue(0 <= first < second <= 1)


if __name__ == "__main__":
    unittest.main()
