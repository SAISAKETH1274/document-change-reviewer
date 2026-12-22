"""Load a local MiniLM sentence-similarity encoder."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .semantics import open_onnx_session, run_onnx


class ContextualEncoder:
    def __init__(self, checkpoint: Path):
        from tokenizers import Tokenizer

        checkpoint = checkpoint.expanduser().resolve()
        tokenizer = checkpoint.parent.parent / "tokenizer.json"
        if not checkpoint.is_file() or not tokenizer.is_file():
            raise ValueError("Expected a local ONNX checkpoint under onnx/ and tokenizer.json alongside onnx/.")
        self.session = open_onnx_session(checkpoint)
        self.inputs = {item.name for item in self.session.get_inputs()}
        if not self.inputs <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError("Unexpected sentence encoder inputs.")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError("The sentence encoder tokenizer has no padding token.")
        self.tokenizer.enable_padding(pad_id=pad_id)
        self.tokenizer.enable_truncation(max_length=256)

    def encode(self, texts: list[str]) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), 24):
            tokens = self.tokenizer.encode_batch(texts[start:start + 24])
            mask = np.asarray([entry.attention_mask for entry in tokens], dtype=np.int64)
            feeds = {
                "input_ids": np.asarray([entry.ids for entry in tokens], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.asarray([entry.type_ids for entry in tokens], dtype=np.int64),
            }
            hidden = run_onnx(self.session, ["last_hidden_state"], {key: feeds[key] for key in self.inputs})[0]
            batches.append((hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True))
        return np.concatenate(batches)


@lru_cache(maxsize=1)
def load_contextual_encoder(checkpoint: str) -> ContextualEncoder:
    return ContextualEncoder(Path(checkpoint))
