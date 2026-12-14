import json
import unittest
from pathlib import Path
from capacity import measure


class Capacity(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(Path(__file__).with_name('example.json').read_text())
        self.rows = self.case['rows']

    def test_solved(self):
        m = measure(**self.case)
        self.assertEqual((m['completed'], m['correct'], m['on_time']), (2, 2, 1))
        self.assertEqual((m['correct_min'], m['on_time_min']), (4, 2))
        self.assertEqual(m['peak'], 3)
        self.assertEqual(m['p95_first_s'], 12)
        self.assertEqual(m['stream_rates'], [20, 20, 20])
        self.assertEqual(m['fresh_tokens'], 193000)

    def test_coverage(self):
        for rows in [[], self.rows[:-1], self.rows[:-1] + self.rows[:1]]:
            with self.assertRaises(ValueError):
                measure(self.case['ids'], rows, 20)
        with self.assertRaises(ValueError):
            measure([], [], 20)

    def test_unknown_cache(self):
        self.rows[0]['cached'] = None
        self.assertIsNone(measure(**self.case)['fresh_tokens'])

    def test_all_timeouts(self):
        m = measure(['D'], self.rows[-1:], 20)
        self.assertIsNone(m['p95_first_s'])
        self.assertEqual(m['correct_min'], 0)

    def test_wrong_and_single(self):
        self.rows[0].update(output=1, passed=False)
        m = measure(**self.case)
        self.assertEqual((len(m['stream_rates']), m['correct']), (2, 1))

    def test_bad_values(self):
        for change in [dict(first=-1), dict(first=19), dict(cached=64001),
                       dict(passed='false'), dict(end=float('nan')), dict(finish='?')]:
            with self.assertRaises(ValueError):
                measure(['A'], [dict(self.rows[0], **change)], 20)
