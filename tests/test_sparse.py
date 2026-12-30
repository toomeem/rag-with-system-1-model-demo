import unittest

from s1rag.ingest.collection import sparse_term_vector


class SparseTests(unittest.TestCase):
    def test_term_counts_are_stable_sorted_and_casefolded(self) -> None:
        first = sparse_term_vector("Vice City vice")
        second = sparse_term_vector("Vice City vice")
        self.assertEqual(list(first.indices), list(second.indices))
        self.assertEqual(list(first.values), list(second.values))
        self.assertEqual(list(first.indices), sorted(first.indices))
        self.assertEqual(sorted(first.values), [1.0, 2.0])

    def test_punctuation_has_no_terms(self) -> None:
        empty = sparse_term_vector("...")
        self.assertEqual(list(empty.indices), [])
        self.assertEqual(list(empty.values), [])


if __name__ == "__main__":
    unittest.main()
