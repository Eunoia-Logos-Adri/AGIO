import unittest

from alertas_rodantes import analyze


class RollingAlertTests(unittest.TestCase):
    def test_reference_uses_only_previous_same_group_values(self):
        rows = [
            {"block": "A", "value": "10"},
            {"block": "A", "value": "10"},
            {"block": "A", "value": "10"},
            {"block": "A", "value": "10"},
            {"block": "A", "value": "10"},
            {"block": "A", "value": "31"},
        ]
        result = list(analyze(rows, "value", ("block",), window=5, factor=3))

        self.assertEqual(result[4]["flag"], "warmup")
        self.assertEqual(result[5]["reference_median"], "10")
        self.assertEqual(result[5]["value_to_reference"], "3.1")
        self.assertEqual(result[5]["flag"], "flag")

    def test_groups_have_independent_warmup_and_history(self):
        rows = [
            {"block": "A", "value": "1"},
            {"block": "B", "value": "100"},
            {"block": "A", "value": "1"},
            {"block": "B", "value": "100"},
        ]
        result = list(analyze(rows, "value", ("block",), window=2))

        self.assertEqual([row["flag"] for row in result], ["warmup"] * 4)
        self.assertEqual(result[2]["reference_n"], 1)

    def test_low_direction_flags_a_drop(self):
        rows = [{"value": str(value)} for value in (8, 8, 8, 8, 8, 2)]
        result = list(analyze(rows, "value", window=5, factor=3, direction="low"))

        self.assertEqual(result[-1]["flag"], "flag")
        self.assertEqual(result[-1]["value_to_reference"], "0.25")

    def test_zero_reference_does_not_invent_ratio_or_alert(self):
        rows = [{"value": "0"} for _ in range(5)] + [{"value": "1"}]
        result = list(analyze(rows, "value", window=5))

        self.assertEqual(result[-1]["flag"], "no_positive_baseline")
        self.assertEqual(result[-1]["value_to_reference"], "")

    def test_bad_values_and_missing_columns_fail(self):
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            list(analyze([{"value": "nan"}], "value"))
        with self.assertRaisesRegex(ValueError, "missing metric column"):
            list(analyze([{}], "value"))

    def test_window_and_factor_are_validated(self):
        with self.assertRaisesRegex(ValueError, "window"):
            list(analyze([], "value", window=0))
        with self.assertRaisesRegex(ValueError, "factor"):
            list(analyze([], "value", factor=1))


if __name__ == "__main__":
    unittest.main()
