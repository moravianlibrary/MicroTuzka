from __future__ import annotations

import numpy as np


def decode_events(events: np.ndarray, vocab: list[str], length: int | None = None) -> dict:
    values = np.asarray(events)
    if values.shape[1] >= 3:
        length = int(values[0, 2]) if length is None and len(values) else length
        values = values[:length, :2]
    elif length is not None:
        values = values[:length]
    event_ids = values[:, 0].astype(np.int32, copy=False)
    probabilities = values[:, 1]
    positions = np.flatnonzero(event_ids)
    chars = [(vocab[int(event_ids[position]) - 1], int(position),
              float(probabilities[position])) for position in positions]
    text = "".join(char for char, _, _ in chars)
    confidence = float(np.mean([prob for _, _, prob in chars])) if chars else 0.0
    words, current = [], []
    for char, timestep, probability in chars:
        if char == " ":
            if current:
                words.append(("".join(item[0] for item in current), current[0][1],
                              timestep - 1, float(np.mean([item[2] for item in current]))))
                current = []
        else:
            current.append((char, timestep, probability))
    if current:
        words.append(("".join(item[0] for item in current), current[0][1],
                      current[-1][1], float(np.mean([item[2] for item in current]))))
    return {"text": text, "confidence": confidence, "words": words}


def collapse_ids(xp, ids, probabilities, lengths):
    ids = ids.astype(xp.int32)
    if probabilities is None:
        probabilities = xp.zeros(ids.shape, dtype=xp.float32)
    previous = xp.concatenate((xp.zeros_like(ids[:, :1]), ids[:, :-1]), axis=1)
    events = (ids != 0) & (ids != previous)
    positions = xp.arange(ids.shape[1], dtype=xp.float32)[None, :]
    packed = xp.zeros((ids.shape[0], ids.shape[1], 3), dtype=xp.float32)
    packed[:, :, 0] = xp.where(events, ids, 0)
    packed[:, :, 1] = xp.where(events, probabilities, 0)
    packed[:, :, 2] = lengths[:, None]
    return packed


def collapse_argmax(xp, logits, lengths):
    ids = logits.argmax(axis=-1)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_logits = xp.exp(shifted)
    probabilities = exp_logits.max(axis=-1) / exp_logits.sum(axis=-1)
    return collapse_ids(xp, ids, probabilities, lengths)
