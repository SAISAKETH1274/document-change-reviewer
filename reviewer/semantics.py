"""Optional, local-only pretrained embeddings for clause retrieval."""

from functools import lru_cache
from pathlib import Path


class EmbeddingError(RuntimeError):
    """The optional local encoder could not represent the input."""


class ContextualEmbeddingError(EmbeddingError):
    """The optional span encoder could not represent the input."""


class RerankingError(RuntimeError):
    """The optional cross-encoder could not score the candidate links."""


def open_onnx_session(checkpoint: Path):
    from onnxruntime import InferenceSession, SessionOptions, disable_telemetry_events

    options = SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    disable_telemetry_events()
    try:
        return InferenceSession(str(checkpoint), options, providers=["CPUExecutionProvider"])
    except Exception as error:
        # ONNX Runtime's native exceptions do not derive from RuntimeError.
        raise RuntimeError(f"Could not load the local ONNX checkpoint {checkpoint.name}.") from error


def run_onnx(session, output_names, feeds):
    try:
        return session.run(output_names, feeds)
    except Exception as error:
        raise RuntimeError("The local ONNX model could not score the input.") from error


@lru_cache(maxsize=1)
def load_local_model(directory: str):
    location = Path(directory).expanduser().resolve()
    if not location.is_dir():
        raise ValueError("SEMANTIC_MODEL_DIR must name an existing local directory.")
    from model2vec import StaticModel

    return StaticModel.from_pretrained(location)
