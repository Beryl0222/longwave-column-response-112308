"""核对交换资料的字段和数值关系。"""
import json
from pathlib import Path
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "data" / "exchange.json"
        self.data = json.loads(source.read_text(encoding="utf-8"))

    def test_exchange_data(self):
        self.assertEqual(self.data['rows'][1][3:5], [0., 1.])
        self.assertEqual(self.data['rows'][2][3:], [1., 1., 0., 0., 0.])
        self.assertNotIn(3, self.data['packets'][0]['rows'])
