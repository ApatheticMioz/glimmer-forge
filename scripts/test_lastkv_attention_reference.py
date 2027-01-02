import math
import unittest

from lastkv_attention_reference import attention


def row(key, value):
    return ([[key]], [[value]])


class AttentionTests(unittest.TestCase):
    def test_first_chunk_uses_consumer_keys_and_values(self):
        actual = attention([[1]], [row(0, 2), row(1, 4)], [], 2, [0.5])
        self.assertAlmostEqual(actual[0][0], (2 + 4 * math.e) / (1 + math.e))

    def test_boundary_blends_keys_and_values_before_attention(self):
        actual = attention([[1]], [row(0, 2), row(0, 4)], [row(2, 6)], 1, [0.5])
        self.assertAlmostEqual(actual[0][0], 4)
        actual = attention([[1]], [row(0, 2), row(0, 0)], [row(2, 6)], 1, [0.5])
        self.assertAlmostEqual(actual[0][0], 4 * math.e / (1 + math.e))

    def test_old_chunks_use_only_donor_history(self):
        donor = [row(0, 2), row(0, 8)]
        for expired_value in (0, 999):
            consumer = [row(0, expired_value), row(0, 4), row(0, 12)]
            actual = attention([[0]], consumer, donor, 1, [0.25])
            self.assertAlmostEqual(actual[0][0], 19 / 3)

    def test_each_kv_head_has_its_own_gate_and_query_head_group(self):
        consumer = [([[0], [0]], [[2], [4]]), ([[0], [0]], [[6], [8]])]
        donor = [([[0], [0]], [[10], [12]])]
        actual = attention([[0], [0], [0], [0]], consumer, donor, 1, [0, 1])
        self.assertEqual(actual, [[4], [4], [10], [10]])

    def test_rejects_donor_rows_from_the_active_chunk(self):
        with self.assertRaisesRegex(ValueError, "positions before the active chunk"):
            attention([[0]], [row(0, 1)], [row(0, 1)], 2, [0])


if __name__ == "__main__":
    unittest.main()
