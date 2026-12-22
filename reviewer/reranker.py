"""Run the pretrained MiniLM cross-encoder on local CPU."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from .semantics import open_onnx_session, run_onnx

MAX_TOKENS = 384
BATCH_SIZE = 12
LOGIT_TEMPERATURE = 3.0


class CrossEncoder:
    def __init__(self, directory: str | Path):
        from tokenizers import Tokenizer

        directory = Path(directory).expanduser().resolve()
        model = directory / "onnx" / "model.onnx"
        tokenizer = directory / "tokenizer.json"
        if not model.is_file() or not tokenizer.is_file():
            raise ValueError("Expected tokenizer.json and onnx/model.onnx in the local reranker directory.")

        self.session = open_onnx_session(model)
        self.inputs = tuple(item.name for item in self.session.get_inputs())
        if not set(self.inputs) <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError(f"Unsupported cross-encoder inputs: {', '.join(self.inputs)}")

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError("Cross-encoder tokenizer has no padding token.")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS, strategy="longest_first")

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Average both passage orders because clause correspondence is symmetric."""
        values = []
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start:start + BATCH_SIZE]
            variants = [order for a, b in batch for order in ((a, b), (b, a))]
            tokens = self.tokenizer.encode_batch(variants)
            inputs = {
                "input_ids": np.array([entry.ids for entry in tokens], dtype=np.int64),
                "attention_mask": np.array([entry.attention_mask for entry in tokens], dtype=np.int64),
                "token_type_ids": np.array([entry.type_ids for entry in tokens], dtype=np.int64),
            }
            logits = run_onnx(self.session, None, {name: inputs[name] for name in self.inputs})[0]
            if logits.size != len(variants) or not np.all(np.isfinite(logits)):
                raise ValueError("Cross-encoder returned unsupported scores.")
            scores = expit(logits.reshape(len(batch), 2).mean(axis=1) / LOGIT_TEMPERATURE)
            values.extend(scores.tolist())
        return np.asarray(values)


@lru_cache(maxsize=1)
def load_reranker(directory: str) -> CrossEncoder:
    return CrossEncoder(directory)
