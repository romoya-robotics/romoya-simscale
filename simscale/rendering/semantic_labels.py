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

    Args:
        id_map (Mapping[str, np.ndarray]): ``id`` words of shape ``(N, 4)``,
            ``N + 1`` ``label_offsets`` and the UTF-8 ``label_data`` bytes
            that they delimit.

    Returns:
        dict[int, dict[str, str]]: ``{semantic_id: {semantic_type: label}}``.

    Raises:
        ValueError: If the IDs, offsets and text do not fit together.
    """
    ids = id_map["id"]
    offsets = id_map["label_offsets"]
    if offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer):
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
    return {
        int(words[0]): _parse_label(text[start:end].decode().rstrip("\x00"))
        for words, start, end in zip(
            ids, offsets[:-1], offsets[1:], strict=True
        )
    }
