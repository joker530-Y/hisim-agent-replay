import unittest


class Guard(unittest.TestCase):
    def test_limit(self):
        from branch_guard import decide

        wave = {
            "input": 10000,
            "totals": {"baseline": 0, "refined": 42},
            "rows": [{"hits": {"a": 0, "b": 80}}],
        }
        self.assertEqual(decide([wave])["point"], 0)
        wave["rows"][0]["hits"]["b"] = 81
        self.assertEqual(decide([wave])["point"], 42)
