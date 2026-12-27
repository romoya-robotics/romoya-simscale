import unittest

import numpy as np

from simscale.rendering.semantic_labels import decode_semantic_labels


def id_map(entries: list[tuple[int, str]]) -> dict[str, np.ndarray]:
    """Lay out labels as OVRTX 0.7 does: ID words, offsets and UTF-8 text."""
    ids = [[semantic_id, 0, 0, 0] for semantic_id, _ in entries]
    texts = [text.encode() for _, text in entries]
    return {
        "id": np.array(ids, dtype=np.uint32).reshape(-1, 4),
        "label_offsets": np.cumsum([0, *map(len, texts)], dtype=np.uint64),
        "label_data": np.frombuffer(b"".join(texts), dtype=np.uint8),
    }


class DecodeSemanticLabelsTest(unittest.TestCase):
    def test_reads_each_label_by_semantic_id(self) -> None:
        entries = [
            (2, "class: pot;"),
            (7, "class: café;color: red;"),
            (3, "class: table;\0"),
        ]
        self.assertEqual(
            decode_semantic_labels(id_map(entries)),
            {
                2: {"class": "pot"},
                7: {"class": "café", "color": "red"},
                3: {"class": "table"},
            },
        )

    def test_scene_without_labels(self) -> None:
        self.assertEqual(decode_semantic_labels(id_map([])), {})

    def test_rejects_arrays_that_do_not_fit_together(self) -> None:
        valid = id_map([(2, "class: pot;"), (3, "class: table;")])
        for offsets in ([0, 11], [0, 11, 999], [0, 20, 11]):
            with self.subTest(offsets), self.assertRaises(ValueError):
                decode_semantic_labels(
                    {**valid, "label_offsets": np.array(offsets)}
                )


if __name__ == "__main__":
    unittest.main()
