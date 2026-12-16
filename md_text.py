"""PDF text layer → structured blocks.

Reads a PDF's text layer (PyMuPDF) and turns every visual line into a
typed block dict: field, heading, body, note, signature, or end.

The geometry is the main signal:

  * bold    → titles, form labels, section headings
  * regular → values and narrative
  * colons  → field separators: a standalone ':' span, a trailing ':'
              in a bold or final span, or a trailing ':' sitting far
              from the next span; time colons (16:34:18) and narrative
              colons ('c/o:') are never separators
  * x/y geometry → pairing labels with values, wrapped values,
                   signature blocks, split labels
  * repetition → dedupe of the header block repeated on every page

This module is pure standard library (only `re`). It knows nothing about
Mirage OCR, Cactus Compute, or the file system.
"""

import re

DEBUG = True       # per-line decision logging in page_blocks()

LINE_TOL = 3.0     # max dy (pt) to cluster spans into one visual line
TITLE_Y = 130.0    # top band (pt) where the page-1 title sits
HEADER_Y = 240.0   # top band (pt) where the per-page repeated header sits
HEADING_LEN = 50   # max chars for an all-bold line to count as a heading
HEADING_X = 120.0  # a heading must start this far left (pt)
HEADING_MIN_SIZE = 7.0
VALUE_GAP = 45.0   # x gap (pt) between value tokens that ends a value
COLON_GAP = 8.0    # x gap (pt) after a trailing ':' that makes it a separator
MERGE_DY = 16.0    # max dy (pt) for the line-merge / continuation rules
SIG_ZONE = 240.0   # (pt) how far above the end marker the signature zone runs
SIG_DY = 25.0      # max dy (pt) between consecutive signature lines
ABSORB_LEN = 40    # max chars of a body line eligible for value absorption
ABSORB_DY = 18.0   # max dy (pt) for a value-continuation line
LABEL_SIZE = 8.0   # (pt) form labels are larger than 7.4pt section headers
LABEL_DY = 25.0    # max dy (pt) between a label and its value line
LAB_MIN = 3        # min 'label : value' pairs for a lab-result line
MIN_TEXT = 80      # (chars) below this a page is treated as scanned


def log(*a):
    if DEBUG:
        print(*a)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def clean(v):
    """Normalize a text fragment: collapse spaces, drop a trailing ' -'."""
    if v is None:
        return None
    v = re.sub(r"\s+", " ", v).strip()
    if v.endswith(" -"):
        v = v[:-2].strip()
    return v or None


def is_date_time(t):
    """True for pure date/time text like '(16/07/2021' or '09:38:27)'."""
    t = t.strip()
    return bool(re.fullmatch(r"[\d\s/:\.\-()]+", t)) and any(c.isdigit() for c in t)


def is_page_no(t):
    return re.fullmatch(r"page\d+of\d+", norm(t)) is not None


# --------------------------------------------------------------------- spans
class Span:
    __slots__ = ("text", "x0", "y0", "x1", "y1", "size", "bold", "italic",
                 "score", "merged")

    def __init__(self, text, x0, y0, x1, y1, size, bold, italic, score=0.0):
        self.text, self.x0, self.y0, self.x1 = text, x0, y0, x1
        self.y1, self.size, self.bold, self.italic = y1, size, bold, italic
        self.score, self.merged = score, False

    @property
    def yc(self):
        return (self.y0 + self.y1) / 2


class Line:
    """A visual line: a cluster of spans, sorted by x."""

    def __init__(self, spans):
        self.spans = sorted(spans, key=lambda s: s.x0)

    @property
    def yc(self):
        return (min(s.y0 for s in self.spans) + max(s.y1 for s in self.spans)) / 2

    @property
    def y0(self):
        return min(s.y0 for s in self.spans)

    @property
    def x0(self):
        return min(s.x0 for s in self.spans)

    @property
    def x1(self):
        return max(s.x1 for s in self.spans)

    @property
    def size(self):
        return max(s.size for s in self.spans)

    @property
    def all_bold(self):
        return all(s.bold for s in self.spans if s.text.strip())

    @property
    def all_italic(self):
        return all(s.italic for s in self.spans if s.text.strip())

    @property
    def ends_space(self):
        return bool(self.spans) and self.spans[-1].text.endswith((" ", "\t"))

    @property
    def text(self):
        parts, prev_x1 = [], None
        for s in self.spans:
            if not s.text.strip():
                continue
            if prev_x1 is not None and s.x0 - prev_x1 > 3:
                parts.append(" ")
            parts.append(s.text.strip())
            prev_x1 = s.x1
        return " ".join("".join(parts).split())


def spans_of(page):
    out = []
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                if not s["text"].strip():
                    continue
                x0, y0, x1, y1 = s["bbox"]
                flags = s["flags"]
                out.append(Span(s["text"], x0, y0, x1, y1, s["size"],
                                bool(flags & 16), bool(flags & 2), 1.0))
    return out


def build_lines(spans):
    spans = sorted(spans, key=lambda s: s.yc)
    groups = []  # [span list, running y-center]
    for s in spans:
        if groups and abs(s.yc - groups[-1][1]) <= LINE_TOL:
            groups[-1][0].append(s)
            groups[-1][1] = (groups[-1][1] + s.yc) / 2
        else:
            groups.append([[s], s.yc])
    lines = [Line(g) for g, _ in groups]
    lines.sort(key=lambda l: l.yc)
    return lines


def merge_split_lines(lines):
    """Fold fragments that belong to the previous line back into it: a value
    cell split across a line break (a span starting with ':' that sits under
    the previous line's value column, or a line that begins with ':')."""
    out = []
    for ln in lines:
        prev = out[-1] if out else None
        keep = []
        for s in ln.spans:
            t = s.text
            if (prev is not None and t.lstrip().startswith(":")
                    and t.strip() != ":" and ln.yc - prev.yc <= MERGE_DY):
                left = [x for x in ln.spans if x.x1 <= s.x0 + 1.5]
                # merge when nothing, or only a date/time, sits to the left
                if not left or all(is_date_time(x.text) for x in left):
                    s.merged = True
                    prev.spans.append(s)
                    prev.spans.sort(key=lambda x: x.x0)
                    continue
            keep.append(s)
        if not keep:
            continue
        ln = Line(keep)
        if (prev is not None and ln.text.lstrip().startswith(":")
                and not ln.all_bold and ln.yc - prev.yc <= MERGE_DY
                and "endofreport" not in norm(ln.text)):
            for s in ln.spans:
                s.merged = True
            prev.spans.extend(ln.spans)
            prev.spans.sort(key=lambda x: x.x0)
            continue
        out.append(ln)
    return out


# ------------------------------------------------------------- field parsing
def colon_events(ln):
    """Separator-colon positions: (x, span, p); p is the in-span colon index,
    -1 for a standalone ':' span."""
    evs = []
    n = len(ln.spans)
    for i, s in enumerate(ln.spans):
        if s.merged or not s.text.strip():
            continue
        t = s.text
        if t.strip() == ":":
            evs.append((s.x0, s, -1))
            continue
        if t.lstrip().startswith(":"):
            p = t.index(":")
            evs.append((s.x0 + (p / len(t)) * (s.x1 - s.x0), s, p))
            continue
        p = t.rfind(":")
        if p < 0 or t[p + 1:].strip():
            continue  # no colon, or a word follows it (time, narrative)
        if s.bold or i == n - 1 or (i + 1 < n and ln.spans[i + 1].x0 - s.x1 > COLON_GAP):
            evs.append((s.x0 + (p / len(t)) * (s.x1 - s.x0), s, p))
    evs.sort(key=lambda e: e[0])
    out = []
    for e in evs:
        if out and e[0] - out[-1][0] < 4:
            continue  # double-drawn colon
        out.append(e)
    return out


def join_spans(items, gap=3.0, stop=None):
    """Join (text, x0, x1[, bold]) fragments with a space across gaps;
    stop ending the value once the gap exceeds `stop`."""
    parts, prev_x1 = [], None
    for text, x0, x1, *rest in items:
        text = text.strip()
        if not text:
            continue
        if prev_x1 is not None:
            if stop is not None and x0 - prev_x1 > stop:
                break
            if x0 - prev_x1 > gap:
                parts.append(" ")
        parts.append(text)
        prev_x1 = x1
    return " ".join("".join(parts).split())


def lab_pairs(ln):
    """'label : value , label : value' pairs (lab-result lines). The colon may
    sit flush against the label ('MCHC: 33.8') when spans were merged."""
    ms = list(re.finditer(r"(\S+)\s*:\s+", ln.text))
    pairs = []
    for i, m in enumerate(ms):
        label = m.group(1)
        if len(label) < 2 or ":" in label or label.startswith(("-", "(")):
            continue
        end = ms[i + 1].start() if i + 1 < len(ms) else len(ln.text)
        seg = ln.text[m.end():end]
        if i + 1 < len(ms) and ", " in seg:
            seg = seg.rsplit(", ", 1)[0]
        pairs.append((label, clean(seg)))
    return pairs


def mkfield(label, value, ln, vx0=None, vx1=None, lx0=None):
    value = clean(value)
    if value:
        m = re.fullmatch(r"(\d+\.\d+)\s+(\d+\.\d+)", value)
        if m:  # "56.66 70.44" -> "56.66 - 70.44"
            value = f"{m.group(1)} - {m.group(2)}"
    label = (label or "").strip()
    if label.endswith(":"):
        label = label[:-1].rstrip()
    return {"type": "field", "label": label, "value": value, "yc": ln.yc,
            "vx0": vx0, "vx1": vx1, "lx0": lx0 if lx0 is not None else ln.x0}


def extract_colon_fields(ln):
    """(label, value) fields from a line carrying separator colons; None if
    the line is not a field line."""
    evs = colon_events(ln)
    if not evs:
        lab = lab_pairs(ln)
        if len(lab) >= LAB_MIN:
            return [mkfield(l, v, ln) for l, v in lab]
        return None
    has_bold = any(s.bold and s.text.strip() for s in ln.spans)
    sep_ids = {id(s) for _, s, _ in evs}
    fields = []
    prev_end = 0.0
    for i, (cx, cspan, p) in enumerate(evs):
        nxt_cx = evs[i + 1][0] if i + 1 < len(evs) else None
        li, vi = [], []
        for s in ln.spans:
            txt = s.text.strip()
            if not txt:
                continue
            if s is cspan and p >= 0:
                if s.text[:p].strip():
                    li.append((s.text[:p], s.x0, cx, s.bold))
                if s.text[p + 1:].strip():
                    vi.append((s.text[p + 1:], cx, s.x1, s.bold))
                continue
            if id(s) in sep_ids:
                continue  # another separator span: handled at its own turn
            if s.x1 <= cx + 1.5 and s.x0 >= prev_end - 1.5:
                li.append((s.text, s.x0, s.x1, s.bold))
            elif s.x0 >= cx - 3 and (nxt_cx is None or s.x0 < nxt_cx - 1.5):
                vi.append((s.text, s.x0, s.x1, s.bold))
        if has_bold:
            bi = [it for it in li if it[3]]
            label_items = bi if bi else li
            value_items = [it for it in vi if not it[3]]
        else:
            label_items, value_items = li, vi
        while (len(label_items) > 1
                and label_items[0][0].strip().lower() in ("yes", "no", "-")
                and label_items[1][1] - label_items[0][2] >= COLON_GAP):
            # stray checkbox answers from the previous field ('No', '-')
            # sitting in the gap before this label ('No - Mucositis :')
            label_items = label_items[1:]
        label = join_spans(label_items)
        prev_end = cx
        if not label or len(label) > 45:
            continue
        value = join_spans(value_items, stop=VALUE_GAP)
        fields.append(mkfield(label, value, ln,
                              vx0=value_items[0][1] if value_items else None,
                              vx1=value_items[-1][2] if value_items else None,
                              lx0=label_items[0][1]))
    return fields or None


def extract_bold_prefix(ln):
    """(prefix, rest, reg_spans) when the line is bold span(s) followed by
    regular span(s) and carries no separator colon."""
    if colon_events(ln):
        return None
    spans = [s for s in ln.spans if s.text.strip()]
    if len(spans) < 2 or not spans[0].bold:
        return None
    i = 0
    while i < len(spans) and spans[i].bold:
        i += 1
    if i >= len(spans) or any(s.bold for s in spans[i:]):
        return None
    prefix = join_spans([(s.text, s.x0, s.x1) for s in spans[:i]])
    rest = join_spans([(s.text, s.x0, s.x1) for s in spans[i:]])
    if not prefix or not rest:
        return None
    return prefix, rest, spans[i:]


def two_segment_field(ln):
    """'Label   225' : a short label, a wide gap, a short value token, no
    colons, no bold."""
    if any(s.bold and s.text.strip() for s in ln.spans) or colon_events(ln):
        return None
    spans = [s for s in ln.spans if s.text.strip()]
    segs, cur = [], [spans[0]]
    for s in spans[1:]:
        if s.x0 - cur[-1].x1 >= 15:
            segs.append(cur)
            cur = [s]
        else:
            cur.append(s)
    segs.append(cur)
    if len(segs) != 2:
        return None
    label = join_spans([(s.text, s.x0, s.x1) for s in segs[0]])
    value = join_spans([(s.text, s.x0, s.x1) for s in segs[1]])
    if not label or len(label) > 50 or not value or len(value) > 20:
        return None
    v = value.lower()
    if not (value[0].isdigit() or value.startswith("-") or v in ("na", "n/a")):
        return None
    return mkfield(label, value, ln, segs[1][0].x0, segs[1][-1].x1, segs[0][0].x0)


# ------------------------------------------------------------- page level
def pick_title(lines):
    best = None
    for ln in lines:
        if ln.y0 >= TITLE_Y or len(ln.text.strip()) < 4:
            continue
        if not any(s.bold for s in ln.spans):
            continue
        if best is None or (ln.size, -ln.y0) > (best.size, -best.y0):
            best = ln
    return (best.text.strip() if best else None), best


def signature_cluster(lines, marker):
    """A run of >= 3 consecutive all-bold lines within SIG_ZONE above the
    end marker -> the signature block."""
    lo = max(0.0, marker.yc - SIG_ZONE)
    zone = [ln for ln in lines if lo < ln.yc < marker.yc]
    best, cur = [], []
    for ln in zone:
        if ln.all_bold and (not cur or ln.yc - cur[-1].yc <= SIG_DY):
            cur.append(ln)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [ln] if ln.all_bold else []
    if len(cur) > len(best):
        best = cur
    return best if len(best) >= 3 else None


def paragraph_after(lines, j):
    """True if the line at j starts a block of >= 2 narrative lines
    (a single short line below a label is its value, not a paragraph)."""
    count = 0
    for k in range(j + 1, len(lines)):
        ln = lines[k]
        if ln.yc - lines[j].yc > 90:
            break
        if any(s.bold and s.text.strip() for s in ln.spans):
            break
        if extract_colon_fields(ln) is not None:
            break
        count += 1
        if count >= 2:
            return True
    return False


def zone_field(ln, lines, j, marker, page_no):
    """Last page, just above the end marker: 'Authorised By' + value line."""
    if marker is None or j + 1 >= len(lines):
        return None
    if not (ln.all_bold and not colon_events(ln) and len(ln.text) <= 45):
        return None
    if not (max(0.0, marker.yc - SIG_ZONE) <= ln.yc <= marker.yc):
        return None
    nxt = lines[j + 1]
    if (nxt.yc - ln.yc <= ABSORB_DY and not nxt.all_bold and not nxt.all_italic
            and len(nxt.text) <= ABSORB_LEN and ln.x0 - 5 <= nxt.x0 <= ln.x0 + 60
            and not is_page_no(nxt.text) and "endofreport" not in norm(nxt.text)
            and marker.yc - nxt.yc <= 40):  # the pair hugs the end marker
        return (mkfield(ln.text, nxt.text, ln, nxt.x0, nxt.x1, ln.x0), nxt)
    return None


def heading_block(text, ln, page_no):
    return {"type": "heading", "text": text, "x0": ln.x0, "yc": ln.yc,
            "page": page_no}


def body_block(text, ln, page_no):
    return {"type": "body", "text": text, "x0": ln.x0, "x1": ln.x1,
            "yc": ln.yc, "page": page_no, "all_bold": ln.all_bold,
            "ends_space": ln.ends_space}


def page_blocks(lines, page_no, n_pages, title_norm, title_line):
    """Classify one page's visual lines into blocks in reading order."""
    is_last = page_no == n_pages
    marker = None
    for ln in lines:
        if "endofreport" in norm(ln.text):
            marker = ln
            break
    if marker is None:
        for ln in lines:
            if is_page_no(ln.text):
                marker = ln
                break
    sig = signature_cluster(lines, marker) if is_last and marker else None
    sig_ids = {id(x) for x in sig} if sig else set()
    consumed = set()
    blocks = []
    if sig:
        blocks.append({"type": "signature", "lines": sig, "page": page_no,
                       "yc": sig[0].yc})
    for j, ln in enumerate(lines):
        t = ln.text
        tn = norm(t)
        if id(ln) in sig_ids or id(ln) in consumed:
            continue
        if title_line is not None and ln is title_line:
            continue
        if page_no > 1 and ln.all_bold and ln.y0 < TITLE_Y and tn == title_norm:
            continue
        if is_page_no(t):
            continue
        if "endofreport" in tn:
            blocks.append({"type": "end", "page": page_no, "yc": ln.yc})
            continue
        if re.search(r"page\d+of\d+", tn):
            continue  # page footer line ('... tested" Page 1 of 2')
        if ln.all_italic:
            blocks.append({"type": "note", "text": t, "page": page_no,
                           "yc": ln.yc, "x0": ln.x0})
            continue
        made = False
        bp = extract_bold_prefix(ln)
        lab = lab_pairs(ln) if bp is not None else []
        if bp is not None and len(lab) >= LAB_MIN:
            # a test/procedure name (or its date) + a lab-pair row
            if is_date_time(bp[0]):
                blocks.append(body_block(bp[0], ln, page_no))
            else:
                blocks.append(heading_block(bp[0], ln, page_no))
            for l, v in lab:
                f = mkfield(l, v, ln, lx0=ln.x0)
                f["page"] = page_no
                blocks.append(f)
            made = True
        if not made:
            fields = extract_colon_fields(ln)
            if fields is not None:
                # a lone label with a paragraph below is a section heading
                if (len(fields) == 1 and not fields[0]["value"]
                        and paragraph_after(lines, j)):
                    blocks.append(heading_block(ln.text.rstrip(": ").strip(),
                                                ln, page_no))
                else:
                    for f in fields:
                        f["page"] = page_no
                        blocks.append(f)
                made = True
        if not made and bp is not None:
            prefix, rest, reg = bp
            if len(prefix) <= 45 and len(rest) <= 120:
                m = re.match(r"^\s*" + re.escape(prefix) + r"\s*:\s*",
                             rest, re.I)
                value = rest[m.end():] if m else rest
                f = mkfield(prefix, value, ln, reg[0].x0, reg[-1].x1,
                            next((s.x0 for s in ln.spans if s.bold), ln.x0))
                f["page"] = page_no
                blocks.append(f)
                made = True
        if not made:
            f2 = two_segment_field(ln)
            if f2:
                f2["page"] = page_no
                blocks.append(f2)
                made = True
        if not made:
            zf = zone_field(ln, lines, j, marker, page_no)
            if zf:
                f, nxt = zf
                f["page"] = page_no
                blocks.append(f)
                consumed.add(id(nxt))
                made = True
        if (not made and ln.all_bold and not is_date_time(t)
                and len(t) <= HEADING_LEN and ln.x0 <= HEADING_X
                and ln.size >= LABEL_SIZE and not colon_events(ln)):
            # a form label whose value sits on the next line in the same
            # column(s): 'HISTORY' / 'as per records'. A paragraph below
            # (>= 3 narrative lines) means it is a section heading instead.
            if j + 1 < len(lines):
                nxt = lines[j + 1]
                if (nxt.yc - ln.yc <= LABEL_DY
                        and not nxt.all_bold and not nxt.all_italic
                        and len(nxt.text) <= ABSORB_LEN
                        and ln.x0 - 5 <= nxt.x0 <= ln.x0 + 60
                        and not is_page_no(nxt.text)
                        and "endofreport" not in norm(nxt.text)
                        and nxt.text.lstrip()[:1] not in "(*"
                        and extract_colon_fields(nxt) is None
                        and extract_bold_prefix(nxt) is None
                        and two_segment_field(nxt) is None
                        and not paragraph_after(lines, j + 1)):
                    f = mkfield(t.rstrip(": ").strip(), nxt.text, ln,
                                vx0=None, vx1=None, lx0=ln.x0)
                    f["page"] = page_no
                    blocks.append(f)
                    consumed.add(id(nxt))
                    made = True
        if not made:
            if (ln.all_bold and len(t) <= HEADING_LEN and ln.x0 <= HEADING_X
                    and ln.size >= HEADING_MIN_SIZE and not is_date_time(t)):
                blocks.append(heading_block(t.rstrip(": ").strip(), ln, page_no))
                made = True
        if not made:
            blocks.append(body_block(t, ln, page_no))
    for b in blocks:
        if b["type"] == "field":
            log(f"   F {b['label']!r} = {b['value']!r}")
        elif b["type"] == "heading":
            log(f"   H {b['text']!r}")
        elif b["type"] == "body":
            log(f"   B {b['text'][:60]!r}")
        elif b["type"] == "signature":
            log(f"   S signature ({len(b['lines'])} lines)")
        elif b["type"] == "note":
            log(f"   N {b['text'][:60]!r}")
        elif b["type"] == "end":
            log(f"   end marker")
    return blocks


# ---------------------------------------------------------- post-processing
def attach_dates(blocks):
    """A bare date/time line right under a heading belongs to it."""
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b["type"] == "body" and is_date_time(b["text"]):
            h = None
            for k in range(i - 1, -1, -1):
                if blocks[k]["type"] != "field":
                    h = blocks[k]
                    break
            if (h is not None and h["type"] == "heading" and h["page"] == b["page"]
                    and b["yc"] - h["yc"] <= 40 and abs(b["x0"] - h["x0"]) <= 30):
                h["text"] = (h["text"] + " " + b["text"]).strip()
                del blocks[i]
                continue
        i += 1
    return blocks


def merge_headings(blocks):
    """Merge consecutive heading lines ('CBC+DIFF' + '(16/07/2021' ...)."""
    out = []
    for b in blocks:
        if (b["type"] == "heading" and out and out[-1]["type"] == "heading"
                and out[-1]["page"] == b["page"]
                and b["yc"] - out[-1]["yc"] <= 16
                and abs(b["x0"] - out[-1]["x0"]) <= 15
                and len(out[-1]["text"]) + len(b["text"]) + 1 <= 60):
            out[-1]["text"] += " " + b["text"]
        else:
            out.append(b)
    return out


def label_continuation(blocks):
    """Fold a wrapped label line into the field above
    ('Patient' / 'Location' -> 'Patient Location'), or a wrapped date line
    under a left-column label ('CREATININE' + '(16/07/2021' + '09:38:27)')."""
    out = []
    for b in blocks:
        if (b["type"] == "body" and b.get("all_bold") and len(b["text"]) <= 25
                and (b.get("ends_space") or is_date_time(b["text"]))
                and out and out[-1]["type"] == "field"
                and out[-1]["page"] == b["page"]
                and b["yc"] - out[-1].get("_cont_yc", out[-1]["yc"]) <= MERGE_DY
                and abs(b["x0"] - out[-1]["lx0"]) <= 8):
            out[-1]["label"] = f"{out[-1]['label']} {b['text']}".strip()
            out[-1]["_cont_yc"] = b["yc"]
            continue
        out.append(b)
    for b in out:
        b.pop("_cont_yc", None)
    return out


def absorb(blocks):
    """Pull value lines into the field above:
    - an empty value claims the next short body line (no alignment needed)
    - a non-empty value appends the next aligned short body lines."""
    i, n = 0, len(blocks)
    while i < n:
        b = blocks[i]
        if b["type"] != "field":
            i += 1
            continue
        last_yc = b["yc"]
        if not b["value"]:
            j = i + 1
            if (j < n and blocks[j]["type"] == "body"
                    and blocks[j]["page"] == b["page"]
                    and len(blocks[j]["text"]) <= ABSORB_LEN):
                nb = blocks[j]
                b["value"] = clean(nb["text"])
                b["vx0"], b["vx1"] = nb["x0"], nb["x1"]
                last_yc = nb["yc"]
                del blocks[j]
                n -= 1
        while True:
            j = i + 1
            while (j < n and blocks[j]["type"] == "field"
                   and abs(blocks[j]["yc"] - b["yc"]) <= 2.0):
                j += 1  # sibling fields from the same visual line
            if (j < n and blocks[j]["type"] == "body"
                    and blocks[j]["page"] == b["page"]
                    and len(blocks[j]["text"]) <= ABSORB_LEN
                    and b["vx0"] is not None
                    and b["vx0"] - 20 <= blocks[j]["x0"] <= b["vx1"] + 5
                    and blocks[j]["yc"] - last_yc <= ABSORB_DY):
                nb = blocks[j]
                b["value"] = clean(f"{b['value']} {nb['text']}")
                b["vx1"] = nb["x1"]
                last_yc = nb["yc"]
                del blocks[j]
                n -= 1
            else:
                break
        i += 1
    return blocks


def dedupe_headers(blocks):
    """Drop the header block repeated at the top of every page."""
    seen_f, seen_b = set(), set()
    out = []
    for b in blocks:
        if b["yc"] < HEADER_Y:
            if b["type"] == "field":
                key = (norm(b["label"]), norm(b["value"] or ""))
                if b["page"] > 1 and key in seen_f:
                    continue
                seen_f.add(key)
            elif b["type"] == "body":
                key = norm(b["text"])
                if b["page"] > 1 and key in seen_b:
                    continue
                seen_b.add(key)
        out.append(b)
    return out


def join_wrapped(blocks):
    """Glue PDF hard-wrapped narrative lines into one bullet: a wide line
    (cut near the right margin, not finished with sentence punctuation)
    whose next line restarts at the left margin with a lowercase word.
    Short list items and date-stamped entries stay separate."""
    i = 0
    while i + 1 < len(blocks):
        b, nb = blocks[i], blocks[i + 1]
        if (b["type"] == "body" and nb["type"] == "body"
                and b["page"] == nb["page"]
                and not b["all_bold"] and not nb["all_bold"]
                and nb["yc"] - b["yc"] <= 14
                and b["x1"] >= 440 and nb["x0"] <= 60
                and b["text"].rstrip()[-1] not in ".,;:!)?'-"
                and nb["text"][:1].islower()
                and not re.match(r"\d{1,2}/\d{1,2}", nb["text"])):
            b["text"] = clean(f"{b['text']} {nb['text']}")
            b["x1"] = nb["x1"]
            b["yc"] = nb["yc"]
            del blocks[i + 1]
            continue
        i += 1
    return blocks


def post_blocks(blocks):
    blocks = attach_dates(blocks)
    blocks = merge_headings(blocks)
    blocks = label_continuation(blocks)
    blocks = absorb(blocks)
    blocks = join_wrapped(blocks)
    blocks = dedupe_headers(blocks)
    return blocks
