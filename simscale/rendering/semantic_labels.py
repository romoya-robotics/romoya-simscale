"""Decode the labels that OVRTX 0.7 returns with a segmentation image."""

from collections.abc import Mapping

import numpy as np


def _parse_label(text: str) -> dict[str, str]:
    pairs = (part.split(":", 1) for part in text.split(";") if ":" in part)
    return {kind.strip(): label.strip() for kind, label in pairs}


def decode_semantic_labels(
    id_map: Mapping[str, np.ndarray],
) -> dict[int, dict[str, str]]:
    """Decode the SemanticIdMap arrays into labels keyed by semantic ID.

    Isaac Lab 3.0 decodes only the single-buffer layout of OVRTX 0.5.
    The first word of each row is an unsigned 32-bit semantic ID.
    Isaac Lab reserves IDs 0 and 1 for background and unlabelled pixels.

    Args:
        id_map: Integer ``id`` words of shape ``(N, 4)``,
            ``N + 1`` ``label_offsets`` and the UTF-8 ``label_data`` bytes
            that they delimit.

    Returns:
        dict[int, dict[str, str]]: ``{semantic_id: {semantic_type: label}}``.

    Raises:
        ValueError: If the arrays are inconsistent, an ID is reserved or
            out of range, or a semantic ID has conflicting labels.
    """
    ids = id_map["id"]
    if ids.dtype.kind not in "iu":
        raise ValueError(
            f"Expected integer SemanticIdMap IDs, got {ids.dtype}"
        )
    offsets = id_map["label_offsets"]
    if offsets.ndim != 1 or offsets.dtype.kind not in "iu":
        raise ValueError(
            "Expected a vector of integer SemanticIdMap offsets, "
            f"got shape {offsets.shape} and dtype {offsets.dtype}"
        )
    text = id_map["label_data"].tobytes()
    if ids.shape != (len(offsets) - 1, 4):
        raise ValueError(
            f"SemanticIdMap IDs of shape {ids.shape} do not match "
            f"{len(offsets)} label offsets"
        )
    if (
        offsets[0] < 0
        or offsets[-1] > len(text)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError(
            f"SemanticIdMap label offsets {offsets} are invalid for "
            f"{len(text)} bytes of text"
        )
    labels: dict[int, dict[str, str]] = {}
    for words, start, end in zip(ids, offsets[:-1], offsets[1:], strict=True):
        semantic_id = int(words[0])
        if not 2 <= semantic_id < 2**32:
            raise ValueError(f"Invalid SemanticIdMap ID {semantic_id}")
        label = _parse_label(text[start:end].decode().rstrip("\x00"))
        if semantic_id in labels and labels[semantic_id] != label:
            raise ValueError(
                f"Conflicting SemanticIdMap labels for ID {semantic_id}"
            )
        labels[semantic_id] = label
    return labels
