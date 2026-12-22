"""Extract text clauses and their source pages from text-based PDFs."""

from dataclasses import dataclass
from io import BytesIO
import re
import unicodedata

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 40
MAX_TEXT = 120_000
MAX_CLAUSES = 250
NUMBERED = re.compile(r"^(?:(?P<prefix>§|Sec\.)\s*)?(?P<number>\d+(?:\.\d+)*\.?)[ \t]+(?P<title>\D.+)$")
MARKER = re.compile(r"^((?:\(\s*[a-zA-Z0-9]+\s*\)\s*)+)")
INLINE_MARKER = re.compile(r"(?<=[.;:])\s+(?=\([a-zA-Z0-9]+\)\s+[A-Z])")
ROMAN = re.compile(r"(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)")
PAGE_LABEL = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d+ of \d+)$", re.I)
CITATION_TAIL = re.compile(r"^(?:C\.?F\.?R\.?|F\.?R\.?|U\.?S\.?C\.?|Stat\.)\s", re.I)


class DocumentError(ValueError):
    """An input cannot be compared within the supported limits."""


@dataclass(frozen=True)
class Evidence:
    page: int | None
    quote: str


@dataclass(frozen=True)
class Scope:
    number: str
    text: str
    page: int | None


@dataclass(frozen=True)
class Clause:
    id: int
    number: str
    title: str
    heading_page: int | None
    evidence: tuple[Evidence, ...]
    parents: tuple[Scope, ...] = ()

    @property
    def text(self) -> str:
        text = " ".join(item.quote for item in self.evidence)
        marker = MARKER.match(text) if self.number.startswith("(") else None
        if marker and "".join(marker[1].split()) == self.number:
            return text[marker.end():]
        return text


class ProvisionPath:
    """Track parent labels and their original wording within one section."""

    def __init__(self):
        self.levels: dict[int, Scope] = {}

    def add(self, number: str, text: str, page: int | None, *, heading=False) -> tuple[Scope, ...]:
        if heading:
            level = len(number.split(".")) - 1 if number else -1
            if not number:
                self.levels.clear()
        elif not number.startswith("("):
            return tuple(self.levels.values())
        else:
            label = MARKER.match(number)
            if not label:
                return tuple(self.levels.values())
            parts = re.findall(r"\(([^)]+)\)", "".join(label[1].split()))
            marker = parts[-1]
            alpha = self.levels.get(10)
            if len(parts) > 1:
                level = 10 * len(parts)
                prefix = ""
                for depth, part in enumerate(parts[:-1], 1):
                    prefix += f"({part})"
                    prior = self.levels.get(depth * 10)
                    if not prior or prior.number not in (prefix, f"({part})"):
                        self.levels[depth * 10] = Scope(prefix, "", None)
            elif marker.isdigit():
                level = 20
            elif marker.isupper():
                level = 40
            elif ROMAN.fullmatch(marker) and 20 in self.levels and not (
                marker == "i" and alpha and alpha.number == "(h)"
            ):
                level = 30
            else:
                level = 10
        parents = {depth: scope for depth, scope in self.levels.items() if depth < level}
        self.levels = {**parents, level: Scope(number, text, page)}
        return tuple(parents.values())


def normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split())


def _page_lines(source: str):
    for raw in source.splitlines():
        line = " ".join(raw.split())
        if not MARKER.match(line):
            yield line
            continue
        parts = INLINE_MARKER.split(line)
        current = parts[0]
        for part in parts[1:]:
            previous = re.findall(r"\(([A-Za-z0-9]+)\)", MARKER.match(current)[1])[-1]
            marker = MARKER.match(part)[1].strip()[1:-1]
            sequential = (
                previous.isdigit() and marker.isdigit() and int(marker) == int(previous) + 1
                or len(previous) == len(marker) == 1 and previous.isalpha() and marker.isalpha()
                and ord(marker) == ord(previous) + 1
            )
            if sequential:
                yield current
                current = part
            else:
                current += " " + part
        yield current


def parse_pages(pages: list[str]) -> list[Clause]:
    """Recognize headings and nested provisions, preserving their original page quotes."""
    clauses: list[Clause] = []
    number, title, heading_page = "", "", None
    heading = False
    hierarchy = ProvisionPath()
    chunks: dict[int, list[str]] = {}

    def finish():
        nonlocal number, title, heading_page, heading, chunks
        if title or chunks:
            evidence = tuple(Evidence(page, " ".join(lines)) for page, lines in chunks.items())
            clause = Clause(len(clauses) + 1, number, title, heading_page, evidence)
            scope_text = " ".join(part for part in (title, clause.text) if part)
            parents = hierarchy.add(number, scope_text, heading_page, heading=heading)
            clauses.append(Clause(clause.id, number, title, heading_page, evidence, parents))
        number, title, heading_page, chunks = "", "", None, {}
        heading = False

    for page, source in enumerate(pages, 1):
        at_page_start = True
        for line in _page_lines(source):
            if PAGE_LABEL.fullmatch(line):
                continue
            if not line:
                if not at_page_start and chunks and (heading or not number):
                    finish()
                continue
            if label := _heading(line):
                finish()
                number, title = label
                heading = True
                heading_page = page
            else:
                marker = MARKER.match(line)
                if marker:
                    finish()
                    number = "".join(marker[1].split())
                    heading_page = page
                elif at_page_start and not heading and not number and chunks and line[0].isupper():
                    finish()
                chunks.setdefault(page, []).append(line)
            at_page_start = False
    finish()
    return clauses


def _heading(line: str) -> tuple[str, str] | None:
    match = NUMBERED.fullmatch(line)
    if match and len(match.group("title")) <= 110:
        number, title = match["number"], match["title"]
        # A wrapped citation such as "422 of this chapter" is body text.
        if match["prefix"] or not number.isdecimal() or (title[0].isupper() and not CITATION_TAIL.match(title)):
            return number.rstrip("."), title
    if 4 <= len(line) <= 80 and line.isupper() and line[0].isalpha() and not line.endswith("."):
        return "", line
    return None


def read_pdf(data: bytes) -> tuple[list[Clause], int, list[int]]:
    if len(data) > MAX_BYTES:
        raise DocumentError("Each PDF must be 8 MB or smaller.")
    if not data.startswith(b"%PDF-"):
        raise DocumentError("Choose a valid PDF file.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("Password-protected PDFs are unsupported.")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError("Each PDF must have at most 40 pages.")
        pages = []
        total = 0
        for page in reader.pages:
            source = page.extract_text(extraction_mode="layout") or ""
            total += len(source)
            if total > MAX_TEXT:
                raise DocumentError("The PDF contains too much text to compare in one review.")
            pages.append(source)
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError) as error:
        if isinstance(error, DocumentError):
            raise
        raise DocumentError("This PDF could not be read. Try exporting it as a new PDF.") from error
    blank_pages = [i for i, source in enumerate(pages, 1) if not source.strip()]
    clauses = parse_pages(pages)
    if not clauses:
        raise DocumentError("No selectable text was found. Export a text-based PDF or run OCR first.")
    if len(clauses) > MAX_CLAUSES:
        raise DocumentError("Compare at most 250 clauses at once.")
    return clauses, len(pages), blank_pages
