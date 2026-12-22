"""Extract the frozen benchmark sections from two GovInfo annual CFR XML files."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

SECTIONS = (
    "200.100", "200.102", "200.105", "200.111", "200.216", "200.300", "200.304",
    "200.307", "200.324", "200.337", "200.344", "200.466", "200.470", "200.501",
)
ARCHIVE = "https://www.govinfo.gov/bulkdata/CFR/{year}/title-{title}/CFR-{year}-title{title}-vol1.xml"
SECTION_URL = (
    "https://www.govinfo.gov/content/pkg/CFR-{year}-title{title}-vol1/xhtml/"
    "CFR-{year}-title{title}-vol1-part{part}.html#seqnum{section}"
)
LEADING_MARKER = re.compile(r"^((?:\([a-zA-Z0-9]+\)\s*)+)")
INLINE_MARKER = re.compile(r"(?<=[.!?])(?=\([a-z]\)\s+[A-Z])")
SECTION_NUMBER = re.compile(r"^§\s*(\d+\.\d+)\b")


def clean(text: str) -> str:
    return " ".join(text.split())


def text_of(node: ET.Element) -> str:
    return clean("".join(node.itertext()))


def source_url(year: int, title: int, section: str) -> str:
    if (title, year) in {(42, 2023), (16, 2021), (16, 2023)}:
        # GovInfo publishes these editions as single HTML volumes.
        volume = f"CFR-{year}-title{title}-vol1"
        return f"https://www.govinfo.gov/content/pkg/{volume}/html/{volume}.htm"
    return SECTION_URL.format(year=year, title=title, part=section.split(".")[0], section=section)


def passages(section: ET.Element, *, include_examples=False) -> list[dict]:
    result = []
    paragraphs = []
    for child in section:
        if child.tag == "P":
            paragraphs.append((child, ""))
        elif include_examples and child.tag == "EXAMPLE":
            label = clean(child.findtext("HD") or "")
            paragraphs.extend((p, label) for p in child.findall("P"))
    for ordinal, (paragraph, example) in enumerate(paragraphs, 1):
        full = text_of(paragraph)
        for segment, part in enumerate(INLINE_MARKER.split(full), 1):
            prefix = LEADING_MARKER.match(part)
            marker = re.sub(r"\s", "", prefix[1]) if prefix else ""
            text = part[prefix.end():].lstrip() if prefix else part
            heading = ""
            first_style = next(iter(paragraph), None)
            if segment == 1 and first_style is not None and first_style.tag == "I":
                italic = text_of(first_style)
                if italic and text.startswith(italic + " "):
                    heading, text = italic.rstrip("."), text[len(italic):].lstrip()
            result.append({
                "id": len(result) + 1,
                "xml_paragraph": ordinal,
                "xml_segment": segment,
                "marker": marker,
                "heading": heading,
                "text": text,
            })
            if example:
                result[-1]["source_example"] = example
    return result


def extract(path: Path, year: int, title: int, sections: tuple[str, ...], *, include_examples=False):
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    records = {}
    for node in root.iter("SECTION"):
        number = SECTION_NUMBER.match((node.findtext("SECTNO") or "").strip())
        if number and number[1] in sections:
            code = number[1]
            if code in records:
                raise ValueError(f"More than one § {code} in {path}")
            records[code] = {
                "heading": clean(node.findtext("SUBJECT") or ""),
                "url": source_url(year, title, code),
                "clauses": passages(node, include_examples=include_examples),
            }
    if set(records) != set(sections):
        raise ValueError(f"Missing sections in {path}: {set(sections) - set(records)}")
    return records, {
        "edition": year,
        "url": ARCHIVE.format(year=year, title=title),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
    }


def build(before: Path, after: Path, *, title=2, before_year=2024, after_year=2025, sections=SECTIONS,
          include_examples=False):
    previous, previous_source = extract(before, before_year, title, sections, include_examples=include_examples)
    revision, revision_source = extract(after, after_year, title, sections, include_examples=include_examples)
    return {
        "schema_version": 1,
        "sources": {"before": previous_source, "after": revision_source},
        "cases": [
            {"section": code, "before": previous[code], "after": revision[code]}
            for code in sections
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before_xml", type=Path)
    parser.add_argument("after_xml", type=Path)
    parser.add_argument("--title", type=int, default=2)
    parser.add_argument("--before-year", type=int, default=2024)
    parser.add_argument("--after-year", type=int, default=2025)
    parser.add_argument("--sections", nargs="+", default=SECTIONS)
    parser.add_argument("--include-examples", action="store_true", help="Extract paragraphs nested under EXAMPLE")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/holdout/cfr_text.json"))
    args = parser.parse_args()
    data = build(args.before_xml, args.after_xml, title=args.title,
                 before_year=args.before_year, after_year=args.after_year, sections=tuple(args.sections),
                 include_examples=args.include_examples)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
