import unittest

import numpy as np
import pandas as pd

from preprocess import FEATURES, label_power, prepare
from load_data import MEASUREMENTS, read_hourly


class PreprocessTests(unittest.TestCase):
    def test_bundled_data(self):
        frame = read_hourly()
        self.assertEqual(len(frame), 34151)
        self.assertTrue(frame.index.is_monotonic_increasing)
        self.assertFalse(frame.index.has_duplicates)
        self.assertTrue(frame[MEASUREMENTS].notna().all().all())
        self.assertTrue((frame["minutes"] >= 45).all())

    def test_threshold_boundaries(self):
        self.assertEqual(list(label_power(np.array([0, 1, 2, 3, 4]), (1, 3))),
                         ["Low", "Low", "Medium", "Medium", "High"])

    def test_time_split_and_training_thresholds(self):
        index = pd.date_range("2020-01-01", periods=100, freq="h")
        frame = pd.DataFrame({"Global_active_power": np.arange(100),
                              "Global_reactive_power": 1, "Voltage": 240,
                              "Sub_metering_1": 1, "Sub_metering_2": 2,
                              "Sub_metering_3": 3}, index=index)
        train, valid, test, limits = prepare(frame)
        self.assertEqual((len(train), len(valid), len(test)), (60, 20, 20))
        self.assertLess(train.index.max(), valid.index.min())
        self.assertLess(valid.index.max(), test.index.min())
        self.assertTrue(set(FEATURES).issubset(train.columns))
        self.assertAlmostEqual(limits[0], train["Global_active_power"].quantile(1/3))
        self.assertAlmostEqual(limits[1], train["Global_active_power"].quantile(2/3))


if __name__ == "__main__":
    unittest.main()
