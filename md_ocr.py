"""Mirage OCR: the two things the PDF text layer cannot provide.

  1. Letterhead — the hospital name in the top logo band is not part of
     the text layer, so the top band of page 1 is rendered and read with
     `vision.describe(sections=["text"])`.
  2. Scanned-page fallback — a page with almost no usable text layer is
     OCR'd strip by strip as a best-effort fallback.

Everything here feeds the same block dicts that `md_text.page_blocks`
produces, so the downstream assembly does not know the difference.
"""

import re

import pymupdf
from PIL import Image

from md_text import (Span, norm, is_page_no, build_lines, merge_split_lines,
                     extract_colon_fields, heading_block, body_block,
                     HEADING_LEN)

# render scale and strip geometry for the OCR passes
SCALE = 3
STRIP_H = 170      # OCR strip height (rendered px)
STRIP_STEP = 120   # OCR vertical stride


# ----------------------------------------------------------------- letterhead
FAMILY_WORDS = ("MEDICAL", "CENTER", "HOSPITAL", "INSTITUTE", "CLINIC")


def _looks_namey(t):
    """A token that could be part of an institution name (not phone/email/
    address/separator noise)."""
    t = t.strip()
    if (not t or "@" in t or t.startswith((":", "."))
            or t.lower().startswith(("phone", "email", "website", "www"))):
        return False
    return len(re.sub(r"[^A-Za-z]", "", t)) >= 3


def _separate_words(text):
    """Split concatenated institution words the OCR merges: 'MEDICALCENTER'
    -> 'MEDICAL CENTER'."""
    for w in FAMILY_WORDS:
        text = re.sub(rf"(?<=[A-Za-z])({w})(?![A-Za-z])",
                      lambda m: " " + m.group(1), text, flags=re.I)
    return text


def _join_cluster(items, x_lo, x_hi, y_hi):
    """Join the OCR tokens of one letterhead cluster in x order; an
    overlapping re-read of the same word has its duplicated tail trimmed."""
    toks = sorted((t for t in items
                   if x_lo <= t["bbox"][0] < x_hi and t["bbox"][1] < y_hi
                   and _looks_namey(t["string"])),
                  key=lambda t: t["bbox"][0])
    out, prev_x1 = [], None
    for t in toks:
        text = t["string"].strip()
        if out and t["bbox"][0] < prev_x1:
            for k in range(min(6, len(out[-1])), 0, -1):
                if out[-1][-k:].upper() == text[:k].upper():
                    break
            else:
                k = 0
            out[-1] = out[-1][:-k].rstrip()
            joiner = "" if k else " "
            out.append(joiner + text)
        else:
            out.append(text)
        prev_x1 = t["bbox"][2]
    return " ".join("".join(out).split())


def letterhead_of(vision, page, title_norm):
    # 1) the text layer, when the institution block happens to be there
    cands = []
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                x0, y0, x1, y1 = s["bbox"]
                if y0 < 95 and x0 > 240 and s["text"].strip():
                    cands.append((y0, x0, s["text"].strip()))
    if cands:
        cands.sort()
        top = cands[0][0]
        line = sorted((x, t) for y, x, t in cands if y - top <= 4)
        text = " ".join(t for _, t in line)
        if (len(text) >= 5 and len(re.sub(r"[^A-Za-z]", "", text)) >= 5
                and norm(text) != title_norm):
            return text
    # 2) one cropped Mirage call over the top band (the common case):
    #    two candidates - the printed name (top right) and the logo
    #    wordmark (bottom left of the band); the longer clean read wins
    pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE),
                          clip=pymupdf.Rect(0, 0, page.rect.width, 130))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    best = None
    for _ in range(2):  # the OCR is non-deterministic; retry a weak read
        items = vision.describe(img, sections=["text"]).get("text", [])
        for cluster in ((600, 1000, 450), (0, 300, 600)):
            text = _join_cluster(items, *cluster)
            n = norm(text)
            if (len(n) >= 10 and n != title_norm
                    and any(w in n.upper() for w in FAMILY_WORDS)
                    and (best is None or _name_rank(text) > _name_rank(best[0]))):
                best = (text, n)
        if best and _name_rank(best[0])[0] and len(norm(best[0])) >= 15:
            break
    return _separate_words(best[0]) if best else None


def _name_rank(text):
    """(has lowercase, length): a mixed-case read is the printed name,
    an all-caps one is usually the logo wordmark."""
    return (any(c.islower() for c in text), len(norm(text)))


# ------------------------------------------------------- scanned-page OCR
def dedupe_spans(toks):
    """Drop duplicate detections (one mostly inside the other): keep the
    longer string when the scores are close."""
    toks.sort(key=lambda t: (t.yc, t.x0))
    kept = []
    for t in toks:
        for i, k in enumerate(kept):
            inter = (max(0.0, min(t.x1, k.x1) - max(t.x0, k.x0))
                     * max(0.0, min(t.y1, k.y1) - max(t.y0, k.y0)))
            smaller = min((t.x1 - t.x0) * (t.y1 - t.y0),
                          (k.x1 - k.x0) * (k.y1 - k.y0))
            if smaller > 0 and inter / smaller > 0.5:
                if (t.score > k.score + 0.08 or
                        (abs(t.score - k.score) <= 0.08
                         and len(t.text) > len(k.text))):
                    kept[i] = t
                break
        else:
            kept.append(t)
    return kept


def ocr_page_blocks(vision, page, page_no, title_norm):
    """Best-effort blocks for a page without a usable text layer."""
    pix = page.get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    toks = []
    y = 0
    while y < img.height:
        y1 = min(img.height, y + STRIP_H)
        crop = img.crop((0, y, img.width, y1))
        for t in vision.describe(crop, sections=["text"]).get("text", []):
            b = t["bbox"]
            toks.append(Span(t["string"],
                             b[0] * crop.width / 1000,
                             b[1] * crop.height / 1000 + y,
                             b[2] * crop.width / 1000,
                             b[3] * crop.height / 1000 + y,
                             8.0, False, False, t.get("score", 0.0)))
        y += STRIP_STEP
    lines = merge_split_lines(build_lines(dedupe_spans(toks)))
    blocks = []
    for ln in lines:
        t = ln.text
        tn = norm(t)
        if is_page_no(t):
            continue
        if "endofreport" in tn:
            blocks.append({"type": "end", "page": page_no, "yc": ln.yc})
            continue
        if re.search(r"page\d+of\d+", tn):
            continue  # page footer line
        fields = extract_colon_fields(ln)
        if fields:
            for f in fields:
                f["page"] = page_no
            blocks.extend(fields)
            continue
        if t.isupper() and 2 <= len(t) <= HEADING_LEN:
            blocks.append(heading_block(t, ln, page_no))
        else:
            blocks.append(body_block(t, ln, page_no))
    return blocks
