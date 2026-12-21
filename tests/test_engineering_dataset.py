import unittest
from heretic.engineering_dataset import prepare


def example(i):
    return dict(prompt=f"Question {i}", answer="Answer", source="original", license="CC0-1.0", group=f"group-{i % 10}")


class DatasetTests(unittest.TestCase):
    def test_group_split(self):
        rows = [example(i) for i in range(100)]
        train, val = prepare(rows)
        self.assertEqual(len(train)+len(val), 100)
        self.assertTrue(train and val)
        self.assertFalse({r["group"] for r in train} & {r["group"] for r in val})
        self.assertEqual((train,val), prepare(rows))

    def test_duplicates(self):
        row = example(1)
        self.assertEqual(sum(map(len, prepare([row,row]))), 1)
        with self.assertRaises(ValueError):
            prepare([row, dict(row, answer="Other")])

    def test_leakage(self):
        with self.assertRaises(ValueError):
            prepare([example(1)], [" QUESTION  1 "])

    def test_missing_provenance(self):
        with self.assertRaises(ValueError):
            prepare([dict(example(1), license="")])
