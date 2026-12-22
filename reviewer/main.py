"""Local document reviewer web server."""

from collections import Counter
from functools import partial
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .compare import EVENTS, compare_with_report
from .contextual_encoder import load_contextual_encoder
from .document import DocumentError, MAX_BYTES, read_pdf
from .explain import configured_model, explain_changes
from .generalized_groups import propose_generalized_merges
from .reranker import load_reranker
from .semantic_merges import propose_review_merges, propose_review_splits
from .semantics import ContextualEmbeddingError, EmbeddingError, RerankingError, load_local_model
from .sentence_groups import propose_with_phrases, propose_with_sentences
from .structural import propose_groups

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT.parent / "examples"
MODELS = ROOT.parent / ".models"
UPLOAD_MAX = 2 * MAX_BYTES + 128 * 1024
app = FastAPI(
    title="Document Change Reviewer",
    summary="Compare text-based PDFs and inspect page-cited changes.",
)
app.mount("/assets", StaticFiles(directory=ROOT / "static"), name="assets")


@app.middleware("http")
async def limit_uploads(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/api/compare":
        length = request.headers.get("content-length")
        if length is None or not length.isdecimal():
            return JSONResponse(status_code=411, content={"detail": "Send both PDFs with a Content-Length header."})
        if int(length) > UPLOAD_MAX:
            return JSONResponse(status_code=413, content={"detail": "Each PDF must be 8 MB or smaller."})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/config")
def config():
    return {"local_explanations": bool(configured_model())}


@app.get("/examples/{side}.pdf", include_in_schema=False)
def example_pdf(side: str):
    if side not in {"before", "after"}:
        raise HTTPException(404, "Example PDF not found.")
    return FileResponse(EXAMPLES / f"{side}.pdf", media_type="application/pdf")


@app.get("/api/example")
def example():
    return _review(
        (EXAMPLES / "before.pdf").read_bytes(),
        (EXAMPLES / "after.pdf").read_bytes(),
        "Vendor Access Policy v1.pdf",
        "Vendor Access Policy v2.pdf",
    )


@app.post("/api/compare")
async def upload(
    before: UploadFile = File(),
    after: UploadFile = File(),
    explanations: bool = Form(False),
):
    a = await before.read(MAX_BYTES + 1)
    b = await after.read(MAX_BYTES + 1)
    model = configured_model() if explanations else None
    if explanations and not model:
        raise HTTPException(422, "Set OLLAMA_MODEL to enable local summaries.")
    return await run_in_threadpool(
        _review, a, b, _filename(before, "Previous version.pdf"), _filename(after, "New version.pdf"), model
    )


def _filename(file: UploadFile, fallback: str) -> str:
    return Path((file.filename or "").replace("\\", "/")).name[:120] or fallback


def _optional_model(setting, default, load, notices, unavailable):
    value = os.getenv(setting)
    if value == "" or (value is None and not default.exists()):
        return None
    try:
        return load(value or str(default))
    except (ImportError, OSError, RuntimeError, ValueError):
        notices.append(unavailable)
        return None


def _review(a: bytes, b: bytes, a_name: str, b_name: str, model: str | None = None):
    documents = []
    notices = []
    for name, side, data in [(a_name, "Previous version", a), (b_name, "New version", b)]:
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{side}: each PDF must be 8 MB or smaller.")
        try:
            clauses, pages, blank_pages = read_pdf(data)
        except DocumentError as error:
            raise HTTPException(422, f"{side}: {error}") from error
        if blank_pages:
            page_list = ", ".join(str(page) for page in blank_pages)
            notices.append(f"{side} has no extractable text on pages {page_list}. Review those pages separately.")
        documents.append((clauses, {"name": name, "pages": pages, "clauses": len(clauses)}))

    (before, a_info), (after, b_info) = documents
    alignment_mode = os.getenv("SENTENCE_ALIGNMENT", "phrases")
    group_finder = {"1": propose_with_sentences, "phrases": propose_with_phrases}.get(alignment_mode, propose_groups)
    encoder = _optional_model(
        "SEMANTIC_MODEL_DIR", MODELS / "potion-base-8M", load_local_model, notices,
        "The local embedding model could not be loaded. One-to-one retrieval uses lexical matching.",
    )
    contextual = _optional_model(
        "CONTEXTUAL_MODEL_PATH", MODELS / "all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx",
        load_contextual_encoder, notices,
        "The local span encoder could not be loaded. Span-based semantic merge search is unavailable.",
    )
    reranker = _optional_model(
        "RERANKER_MODEL_DIR", MODELS / "ms-marco-MiniLM-L6-v2", load_reranker, notices,
        "The local cross-encoder could not be loaded. Candidate scores use the available retrieval signals.",
    )
    while True:
        semantic_groups = {
            "merge_finder": partial(propose_review_merges, model=contextual),
            "split_finder": partial(propose_review_splits, model=contextual),
        } if contextual is not None else {}
        if contextual is not None and reranker is not None:
            semantic_groups["generalized_finder"] = partial(propose_generalized_merges, model=contextual,
                                                            reranker=reranker)
        try:
            rows, engine = compare_with_report(before, after, encoder, reranker=reranker,
                                               group_finder=group_finder, **semantic_groups)
            break
        except ContextualEmbeddingError:
            contextual = None
            notices.append("The local span encoder could not compare these documents. Other group proposals remain available.")
        except EmbeddingError:
            encoder = None
            notices.append("The local embedding model could not encode these documents. One-to-one retrieval uses lexical matching.")
        except RerankingError:
            reranker = None
            notices.append("The local cross-encoder could not score these documents. Candidate scores use the available retrieval signals.")
    engine["sentence_alignment"] = group_finder is not propose_groups
    engine["phrase_alignment"] = group_finder is propose_with_phrases
    engine["contextual_merges"] = contextual is not None
    engine["contextual_splits"] = contextual is not None
    engine["generalized_merges"] = contextual is not None and reranker is not None
    engine["cross_encoder"] = reranker is not None
    if model:
        notes, failed = explain_changes(rows, model)
        for row in rows:
            if row["id"] in notes:
                row["local_summary"] = notes[row["id"]]
        if failed:
            notices.append("Local summaries are unavailable. The clause comparison is still available.")
    counts = Counter(row["kind"] for row in rows)
    return {
        "documents": {"before": a_info, "after": b_info},
        "counts": {event: counts[event] for event in EVENTS},
        "notices": notices,
        "engine": engine,
        "changes": rows,
    }
