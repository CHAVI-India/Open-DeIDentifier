"""Convert PDF reports into well-structured Markdown files.

A generic, template-free pipeline for a family of clinic-report PDFs
(Tata Medical Center forms).

  * md_text  - reads the PDF text layer and builds the block list
  * md_ocr   - Mirage OCR for the letterhead and scanned pages
  * here     - assembles the blocks into Markdown and runs the batch

Input:  every *.pdf file in the 'inputs/' folder.
Output: 'outputs/<source name>.md' for each one.
"""

import os
import sys

import cactus
import pymupdf

from md_text import (spans_of, build_lines, merge_split_lines, pick_title,
                     norm, page_blocks, post_blocks, join_spans, log,
                     MIN_TEXT)
from md_ocr import letterhead_of, ocr_page_blocks

INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"


# ------------------------------------------------------------------ assembly
def esc(s):
    return (s or "").replace("|", "\\|")


def assemble(blocks, title, letterhead):
    md = []
    if title:
        md += [f"# {title}", ""]
    if letterhead:
        md += [f"> **{letterhead}**", ""]
    buf, notes, seen_notes, ended = [], [], set(), False

    def flush():
        if buf:
            md.append("| Field | Value |")
            md.append("| --- | --- |")
            for f in buf:
                md.append(f"| {esc(f['label'])} | {esc(f['value'] or '-')} |")
            md.append("")
            buf.clear()

    for b in blocks:
        t = b["type"]
        if t == "field":
            buf.append(b)
        elif t == "heading":
            flush()
            md += [f"## {b['text']}", ""]
        elif t == "body":
            flush()
            md.append(f"- {b['text']}")
        elif t == "signature":
            flush()
            md += ["---", ""]
            spans = [s for ln in b["lines"] for s in ln.spans if s.text.strip()]
            # a two-column signature (QR text left, doctor right) splits at
            # the widest gap between x0 positions
            x0s = sorted({s.x0 for s in spans})
            best_gap, best_mid = 0.0, None
            for a, c in zip(x0s, x0s[1:]):
                if c - a > best_gap:
                    best_gap, best_mid = c - a, (a + c) / 2
            groups = ([[s for s in spans if s.x0 < best_mid],
                       [s for s in spans if s.x0 >= best_mid]]
                      if best_mid is not None and best_gap > 60 else [spans])
            for gi, g in enumerate(groups):
                g.sort(key=lambda s: (s.yc, s.x0))
                cur, cur_yc = [], None
                for s in g:
                    if cur and abs(s.yc - cur_yc) <= 4:
                        cur.append(s)
                    else:
                        if cur:
                            md.append(join_spans(
                                [(x.text, x.x0, x.x1)
                                 for x in sorted(cur, key=lambda x: x.x0)]))
                        cur, cur_yc = [s], s.yc
                if cur:
                    md.append(join_spans(
                        [(x.text, x.x0, x.x1)
                         for x in sorted(cur, key=lambda x: x.x0)]))
                if gi < len(groups) - 1:
                    md.append("")
            md += ["", "---", ""]
        elif t == "note":
            k = norm(b["text"])
            if k not in seen_notes:
                seen_notes.add(k)
                notes.append(b["text"])
        elif t == "end":
            ended = True
    flush()
    if notes:
        md += [f"*{n}*" for n in notes]
        md.append("")
    if ended:
        md.append("*End of Report*")
    return "\n".join(md).rstrip() + "\n"


# --------------------------------------------------------------------- main
def convert(vision, pdf_path, md_path):
    """One PDF -> one Markdown file."""
    doc = pymupdf.open(pdf_path)
    n = doc.page_count
    pages = []
    for i in range(n):
        spans = spans_of(doc[i])
        pages.append({"page": doc[i], "spans": spans,
                      "ntext": sum(len(s.text) for s in spans)})
    p1_lines = merge_split_lines(build_lines(pages[0]["spans"]))
    title, title_line = pick_title(p1_lines)
    title_norm = norm(title) if title else ""
    log(f"title = {title!r}")
    blocks = []
    for i, p in enumerate(pages):
        log(f"--- page {i + 1} "
            f"(text layer: {'yes' if p['ntext'] >= MIN_TEXT else 'no'})")
        if p["ntext"] < MIN_TEXT:
            blocks.extend(ocr_page_blocks(vision, p["page"], i + 1, title_norm))
        else:
            lines = (p1_lines if i == 0
                     else merge_split_lines(build_lines(p["spans"])))
            blocks.extend(page_blocks(lines, i + 1, n, title_norm,
                                      title_line if i == 0 else None))
    blocks = post_blocks(blocks)
    letterhead = letterhead_of(vision, doc[0], title_norm)
    log(f"letterhead = {letterhead!r}")
    md = assemble(blocks, title, letterhead)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nwrote {md_path}")


def convert_all():
    """Convert every inputs/*.pdf to outputs/<name>.md.

    Returns (ok, failed) as lists of PDF basenames.
    """
    if not os.path.isdir(INPUT_DIR):
        print(f"'{INPUT_DIR}/' folder not found - put reports there and re-run.")
        return [], []
    pdfs = sorted(os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR)
                  if f.lower().endswith(".pdf"))
    if not pdfs:
        print(f"No PDF files found in '{INPUT_DIR}/' - put reports there "
              f"and re-run.")
        return [], []
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    vision = cactus.Mirage()  # one model instance for the whole batch
    ok, failed = [], []
    for pdf_path in pdfs:
        md_path = os.path.join(
            OUTPUT_DIR, os.path.splitext(os.path.basename(pdf_path))[0] + ".md")
        print(f"\n=== {os.path.basename(pdf_path)} ===")
        try:
            convert(vision, pdf_path, md_path)
            ok.append(os.path.basename(pdf_path))
        except Exception as e:  # keep going if one file misbehaves
            print(f"FAILED {pdf_path}: {e}")
            failed.append(os.path.basename(pdf_path))
    print(f"\nbatch done: {len(ok)} converted" +
          (f", {len(failed)} failed: {', '.join(failed)}" if failed else ""))
    return ok, failed


def main():
    ok, failed = convert_all()
    if "--deid" in sys.argv and ok:
        import deid
        deid.run(use_llm="--llm" in sys.argv, audit="--audit" in sys.argv)


if __name__ == "__main__":
    main()
