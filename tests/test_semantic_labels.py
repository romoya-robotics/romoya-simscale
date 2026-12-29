import numpy as np
import pytest

from simscale.rendering.semantic_labels import decode_semantic_labels


def id_map(entries: list[tuple[int, str]]) -> dict[str, np.ndarray]:
    ids = [[semantic_id, 0, 0, 0] for semantic_id, _ in entries]
    texts = [text.encode() for _, text in entries]
    return {
        "id": np.array(ids, dtype=np.uint32).reshape(-1, 4),
        "label_offsets": np.cumsum([0, *map(len, texts)], dtype=np.uint64),
        "label_data": np.frombuffer(b"".join(texts), dtype=np.uint8),
    }


def test_reads_each_label_by_semantic_id() -> None:
    entries = [
        (2, "class: pot;"),
        (7, "class: café;color: red;"),
        (2**32 - 1, "class: cooktop;"),
        (3, "class: table;\0"),
    ]
    assert decode_semantic_labels(id_map(entries)) == {
        2: {"class": "pot"},
        7: {"class": "café", "color": "red"},
        2**32 - 1: {"class": "cooktop"},
        3: {"class": "table"},
    }


def test_scene_without_labels() -> None:
    assert decode_semantic_labels(id_map([])) == {}


@pytest.mark.parametrize(
    "offsets",
    [[0, 11], [0, 11, 999], [0, 20, 11], [-1, 11, 25], [0, 11.5, 25]],
)
def test_rejects_invalid_offsets(offsets: list[float]) -> None:
    fields = id_map([(2, "class: pot;"), (3, "class: ground;")])
    fields["label_offsets"] = np.array(offsets)
    with pytest.raises(ValueError, match="SemanticIdMap"):
        decode_semantic_labels(fields)


@pytest.mark.parametrize("semantic_id", [-1, 0, 1, 2**32, 2**32 + 1])
def test_rejects_invalid_semantic_id(semantic_id: int) -> None:
    fields = id_map([(2, "class: ground;")])
    fields["id"] = np.array([[semantic_id, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match=str(semantic_id)):
        decode_semantic_labels(fields)


def test_rejects_fractional_id() -> None:
    fields = id_map([(2, "class: ground;")])
    fields["id"] = np.array([[2.5, 0, 0, 0]])
    with pytest.raises(ValueError, match="integer"):
        decode_semantic_labels(fields)


def test_rejects_conflicting_labels_for_one_id() -> None:
    fields = id_map([(2, "class: ground;"), (2, "class: pot;")])
    with pytest.raises(ValueError, match=r"\b2\b"):
        decode_semantic_labels(fields)


def test_repeated_identical_labels_are_consistent() -> None:
    fields = id_map([(2, "class: ground;")] * 2)
    assert decode_semantic_labels(fields) == {2: {"class": "ground"}}


def test_rejects_time_deltas_as_byte_offsets() -> None:
    fields = id_map([(2, "class: pot;")])
    fields["label_offsets"] = np.array([0, 11], dtype="timedelta64[ms]")
    with pytest.raises(ValueError, match="integer"):
        decode_semantic_labels(fields)
