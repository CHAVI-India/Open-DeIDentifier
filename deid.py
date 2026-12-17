"""De-identify PHI in the Markdown reports produced by pdf_to_md.py.

Reads every outputs/*.md and writes a de-identified copy to
outputs/deid/<name>.md. The source PDFs and the original Markdown files
are never touched.

Detection is two-layered; replacement is always deterministic:

  rules    field labels, signature blocks, and name / ID / date / phone
           regexes - fast and offline, catches the structured majority
  LLM      (optional, --llm) a local Qwen model served by SGLang reads
           the rule-processed text and reports, as strict JSON, every
           remaining identifying string: relatives' names, dates in
           arbitrary formats ('16th Sep'2021'), address fragments, ids.
           The model only PROPOSES strings. Every proposal is validated
           to exist verbatim in the document; anything else is dropped.
           Date proposals are cross-checked against the string itself
           (the document wins over a mis-read ISO date), and each
           shifted date is shielded from the rule date passes so it
           cannot be shifted a second time. A second LLM call audits
           the finished file, and any unmasked hit blocks the write
           (fail-closed).

What is replaced (batch-wide, so the same person gets the same token in
every report of a batch):

  patient name (all variants)           -> PATIENT_1, PATIENT_2, ...
  staff name (doctor, dietitian, ...)   -> DOCTOR_1, DOCTOR_2, ...
  other people (relatives, ...)         -> [PERSON]
  MR / IP-OP / order / assessment IDs   -> [ID]
  residential address                   -> [ADDRESS]
  bed / location codes                  -> [BED]
  dates, in any format the detectors    -> shifted by a per-patient
  find                                    offset (1-3 years, deterministic)
                                            so the clinical timeline is
                                            preserved while the real date
                                            is gone; yearless dd/mm dates
                                            are shifted the same way (on a
                                            fixed reference year), keeping
                                            the bare day/month form;
                                            unparseable dates -> [DATE]
  "July 2019" / "Aug (2019)"           -> shifted month and year
  bare month ("in May", "(Sep)")       -> [MONTH]
  e-mail / phone / URL                 -> [EMAIL] / [PHONE] / [URL]
  staff registration number            -> [REG_NO]
  insurer / employment line            -> [INSURANCE]
  TPA / company names                  -> [TPA] / [OTHER]

Kept on purpose (not patient-level PHI): facility name, age, sex,
clinical content, and roles/departments inside signature blocks.

Fail-closed: a file is only written when the deterministic residual
check is clean and, with --llm, the LLM audit finds no leftover PHI.

The token -> value mapping is kept in memory only. With --audit an
opt-in re-identification key (outputs/deid/<name>.audit.md) is written;
treat those files as sensitive - keep them on this machine, delete after
review.

Usage:
  python deid.py                 # rules only
  python deid.py --llm           # + local LLM detector + LLM audit
  python deid.py --llm --audit   # also write the re-identification keys
  python pdf_to_md.py --deid --llm

The LLM endpoint, model, temperature and thinking-mode are read from
environment variables (LLM_URL, LLM_MODEL, LLM_TEMPERATURE,
LLM_ENABLE_THINKING), then the .env file next to this file, then
'config.json' (the "llm" section: url, model, temperature,
enable_thinking) - highest wins. url and model must be set in at least
one source when --llm is used.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import urllib.request
from datetime import date, timedelta

OUTPUT_DIR = "outputs"
DEID_DIR = os.path.join(OUTPUT_DIR, "deid")
CONFIG_FILE = "config.json"
ENV_FILE = ".env"
_LLM_ENV_VARS = ("LLM_URL", "LLM_MODEL", "LLM_TEMPERATURE",
                 "LLM_ENABLE_THINKING")


def _load_env_file():
    """KEY=VALUE pairs from the .env file next to this file; {} if absent.
    Blank lines and # comments are ignored, values may be quoted. Real
    environment variables always win over .env."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        ENV_FILE)
    vals = {}
    if not os.path.isfile(path):
        return vals
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                vals[key] = value
    return vals


def _to_bool(raw):
    raw = raw.lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(raw)


def load_llm_config():
    """LLM settings, highest priority first: real environment
    variables, the .env file, then config.json (the 'llm' section).
    url and model must be set in at least one source; a missing or
    malformed value aborts the run (fail-closed: nothing is written).
    """
    root = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(root, CONFIG_FILE), encoding="utf-8") as f:
            cfg = json.load(f).get("llm", {})
    except OSError:
        cfg = {}  # .env or the environment may supply everything
    except json.JSONDecodeError as e:
        raise SystemExit(f"error: {CONFIG_FILE} is not valid JSON: {e}")

    env = _load_env_file()
    for var in _LLM_ENV_VARS:
        if var in os.environ:
            env[var] = os.environ[var]

    def pick(key, var, cast=None):
        raw = env.get(var)
        if raw is None:
            return cfg.get(key)
        try:
            return cast(raw) if cast is not None else raw
        except ValueError:
            raise SystemExit(f"error: {var}={raw!r} is not a valid value "
                             f"for llm.{key}")

    url, model = pick("url", "LLM_URL"), pick("model", "LLM_MODEL")
    if not url or not model:
        raise SystemExit("error: LLM url/model not set - put LLM_URL and "
                         f"LLM_MODEL in {ENV_FILE} or llm.url/llm.model in "
                         f"{CONFIG_FILE} (required for --llm)")
    temperature = pick("temperature", "LLM_TEMPERATURE", float)
    enable_thinking = pick("enable_thinking", "LLM_ENABLE_THINKING",
                           _to_bool)
    return {"url": url, "model": model,
            "temperature": temperature if temperature is not None else 0,
            "enable_thinking": (enable_thinking
                                if enable_thinking is not None else False)}

MONTHS_FULL = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November",
               "December"]
MONTHS_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
               "Sep", "Oct", "Nov", "Dec"]
_MONTH_INDEX = {}
for _i, _m in enumerate(MONTHS_FULL):
    _MONTH_INDEX[_m.lower()] = _i
for _i, _m in enumerate(MONTHS_ABBR):
    _MONTH_INDEX.setdefault(_m.lower(), _i)
_MONTH_INDEX["sept"] = 8

TITLES = r"(?:Mr|Mrs|Ms|Dr|Prof|Smt|Sri)"
TITLE_PREFIX_RE = re.compile(r"^(?:\b" + TITLES + r"\.?\s*)+", re.I)
TITLE_NAME_RE = re.compile(r"^(?:Dr|Prof)\.?\s*([A-Za-z].*)$", re.I)
DEGREE_BREAK_RE = re.compile(
    r"\s+(?:B\.?\s?Sc|M\.?\s?Sc|MBBS|MD|MS|PhD|BAMS|DCR|FRCR)\b", re.I)

MONTH_NAMES = ("January|February|March|April|May|June|July|August|"
               "September|October|November|December|Jan|Feb|Mar|Apr|Jun|"
               "Jul|Aug|Sept?|Oct|Nov|Dec")
MONTH_WORD_RE = re.compile(r"\b(?:" + MONTH_NAMES + r")\b", re.I)
# month followed by a year: "July 2019", "Aug (2019)", "Sep 2020"
MONTH_YEAR_RE = re.compile(r"\b(" + MONTH_NAMES + r")\b(\s*(?:\(\s*)?)"
                           r"(\d{2,4})\b(\s*\))?")
# a month with no year nearby: "in May.", "Imaging (Sep)"
MONTH_BARE_RE = re.compile(
    r"\b(" + MONTH_NAMES + r")\b(?!\s*(?:\(\s*)?\d{2,4})")
# dd/mm/yy(yyyy), same separator throughout; rejects "12.11pm"-style times
DATE_RE = re.compile(
    r"\b(\d{1,2})([/.])(\d{1,2})(?:\2(\d{2,4}))?\b(?!\s*[ap]m)", re.I)
# a time of day in 24h form: "11:39", "9:08", "11:39:08"; the am/pm guard
# keeps 12h-clock times out of scope (shifting those would corrupt them)
TIME_RE = re.compile(r"\b(2[0-3]|[01]?\d):([0-5]\d)(?::([0-5]\d))?\b"
                     r"(?!\s*[ap]m)", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"https?://\S+")
PHONE_RE = re.compile(
    r"\b\d{3,4}[- ]\d{4}[- ]\d{4}\b|\b\d{5}[- ]\d{5}\b|\b\+?\d{10,12}\b")
REGNO_RE = re.compile(r"\bRegn\.?\s*No\.?\s*:\s*[^\n|]+", re.I)
INSURANCE_RE = re.compile(
    r"(?i)\b(employment status)\s*:\s*[A-Za-z0-9&.,' /-]*\binsurance\b")
# any patient/staff identifier like MR/18/018249, IP/19/000345, SO/22/854489
ID_PATTERN_RE = re.compile(r"\b[A-Z]{1,6}/\d{1,2}/\d{2,8}\b")
# insurance TPA company names, e.g. 'INDIA HEALTH CARE SERVICES TPA PVT'
TPA_RE = re.compile(r"[A-Z0-9&.,' -]*?\bTPA\s+PVT(?:\s+(?:LTD|LIMITED))?\b")
# staff names in narrative lines: 'Dr. X Y', or 'Admitting Doctor - X Y'
NARR_STAFF_TITLE_RE = re.compile(
    r"\b(?:Dr|Prof)\.?\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+)*)", re.I)
NARR_STAFF_LABEL_RE = re.compile(
    r"(?i)\b(admitting doctor|referred by|authorised by|reporting doctor)"
    r"\s*[-:]\s*([A-Za-z][A-Za-z .'\-]*?)(?=[(;,;]|\s*$|\n)")
ID_VALUE_RE = re.compile(r"^[A-Za-z]{1,6}/\d{1,2}/\d{2,8}$")
ROW_RE = re.compile(r"^\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*$")
SIG_HINT_RE = re.compile(r"Regn\.?\s*No\.?|Department of|Fellow|Consultant",
                         re.I)

# normalised field labels, grouped by what their value is
NAME_LABELS = {"name", "patientname"}
ID_LABELS = {"mrno", "mrnumber", "patientno", "patientnumber", "ipopno",
             "testorderno", "assessmentid", "patient"}
ADDRESS_LABELS = {"address"}
BED_LABELS = {"patientbed", "patientlocation"}
STAFF_LABELS = {"admittingdoctor", "referredby", "authorisedby"}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def person_name(raw):
    """'Mr. SAIKAT GUHA' / 'Dr.PS Vijayender Goud' /
    'Ipshita Chandra B.Sc ...' -> the bare name part."""
    s = TITLE_PREFIX_RE.sub("", raw.strip())
    s = DEGREE_BREAK_RE.split(s, 1)[0]
    s = re.sub(r"[,;]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_regexes(words):
    """Patterns that catch a name: stacked titles + full name, title +
    surname, or the bare full name."""
    full = r"\s+".join(re.escape(w) for w in words)
    pats = [
        r"(?:\b" + TITLES + r"\.?\s*)+" + full,
        r"\b" + TITLES + r"\.?\s+" + re.escape(words[-1]) + r"\b",
        full,
    ]
    return [re.compile(p, re.I) for p in pats]


# --------------------------------------------------------------------- batch

class DeidBatch:
    """Entity map shared by every file of a batch."""

    def __init__(self):
        self.patients = {}    # canon -> {"words", "canon", "token", "offset"}
        self.staff_map = {}   # canon -> {"words", "token"}
        self.exact = []       # (raw string, replacement token)

    def _add_exact(self, s, tok):
        s = (s or "").strip()
        if s and all(s != e[0] for e in self.exact):
            self.exact.append((s, tok))

    def patient(self, raw_name):
        nm = person_name(raw_name)
        canon = norm(nm)
        if canon and canon not in self.patients:
            self.patients[canon] = {
                "words": nm.split(),
                "canon": canon,
                "token": "PATIENT_%d" % (len(self.patients) + 1),
                "offset": self._offset(canon),
            }
        return self.patients.get(canon)

    def staff(self, raw_name):
        nm = person_name(raw_name)
        canon = norm(nm)
        if canon and len(canon) >= 4 and canon not in self.staff_map:
            self.staff_map[canon] = {
                "words": nm.split(),
                "canon": canon,
                "token": "DOCTOR_%d" % (len(self.staff_map) + 1),
            }
        return self.staff_map.get(canon)

    @staticmethod
    def _offset(canon):
        h = int(hashlib.sha256(canon.encode()).hexdigest(), 16)
        return 365 + h % 731

    def id_value(self, v):
        self._add_exact(v, "[ID]")

    def address(self, v):
        self._add_exact(v, "[ADDRESS]")

    def bed(self, v):
        self._add_exact(v, "[BED]")


# ----------------------------------------------------------------- extraction

def signature_names(text):
    """Yield the staff name line from each signature block (the region
    between '---' lines that mentions Regn. No. / Department / Fellow /
    Consultant)."""
    regions, cur, in_reg = [], [], False
    for ln in text.splitlines():
        if ln.strip() == "---":
            if in_reg:
                regions.append(cur)
                cur = []
            in_reg = not in_reg
            continue
        if in_reg:
            cur.append(ln)
    for reg in regions:
        if not any(SIG_HINT_RE.search(ln) for ln in reg):
            continue
        for ln in reg:                      # a titled line: 'Dr. X Y'
            m = TITLE_NAME_RE.match(ln.strip())
            if m:
                yield m.group(1)
                break
        else:                               # untitled: 'Ipshita Chandra B.Sc ...'
            for ln in reg:
                s = ln.strip()
                if not s or s[0] in "*-#|":
                    continue
                low = s.lower()
                if low.startswith(("scan", "department", "to ", "http",
                                   "download", "days")) or "regn" in low:
                    continue
                s = DEGREE_BREAK_RE.split(s, 1)[0].strip()
                words = s.split()
                if 1 <= len(words) <= 4 and all(
                        re.match(r"^[A-Za-z][A-Za-z.'&-]*$", w) for w in words):
                    yield s
                    break


def extract(text, batch):
    """Register every entity of one file in the batch map."""
    for line in text.splitlines():
        m = ROW_RE.match(line)
        if not m:
            continue
        label, value = m.group(1), m.group(2)
        if value.startswith("---") or norm(label) in ("field",):
            continue
        L = norm(label)
        if L in NAME_LABELS:
            batch.patient(value)
        elif L in ID_LABELS and (ID_VALUE_RE.match(value)
                                 or re.search(r"/\d", value)):
            batch.id_value(value)
        elif L in ADDRESS_LABELS:
            batch.address(value)
        elif L in BED_LABELS:
            batch.bed(value)
        elif L in STAFF_LABELS:
            batch.staff(value)
    for name in signature_names(text):
        batch.staff(name)
    for m in NARR_STAFF_TITLE_RE.finditer(text):
        batch.staff(m.group(1))
    for m in NARR_STAFF_LABEL_RE.finditer(text):
        batch.staff(m.group(2))


# -------------------------------------------------------------- llm client

DETECT_SYSTEM = """You extract PHI (protected health information) from a clinical report.
The document already contains masked tokens such as PATIENT_1, DOCTOR_1,
[ID], [ADDRESS], [BED], [REG_NO], [TPA], [PHONE], [EMAIL], [URL],
[INSURANCE], [DATE], [MONTH], [PERSON], [OTHER]. Ignore anything that is
already masked.

List every REMAINING string in the document that could identify the
patient, a staff member, or a relative:

- people: a name or name fragment of any person. role: "patient",
  "staff" (doctor, nurse, dietitian, ...), "relative" (family members
  mentioned in the narrative), or "other".
- dates: any absolute date or month+year in ANY format, for example
  17/1/19, 26/4/2021, 08.11.2022, 16th Sep'2021, Dec 2022, Nov (2021).
  "s" = the date part only (never include a time of day).
  "iso" = that date as YYYY-MM-DD, or YYYY-MM when no day is given,
  or null when you cannot determine it.
- ids: patient / MR / IP numbers, order numbers or other identifier
  codes that are not yet masked.
- addresses: home-address fragments (house number, street, locality).
  Never a bare city or country name.
- contact: phone numbers or e-mail addresses.
- other: any other identifying string (company, insurer/TPA, medical
  registration number, employer).

Rules:
- "s" must be copied EXACTLY from the document: same letters, spacing,
  case and punctuation.
- Prefer the longest meaningful span (the full name, not just a
  surname; the full address fragment).
- Do NOT list: the hospital or institution name or its abbreviations
  (Tata Medical Center, TMC, TATAM CENTER), drug names, lab values,
  measurements, diagnoses, clinical abbreviations, ages, sex, section
  headings, or relative time expressions ("yesterday", "3 days ago").

Reply with JSON only - no markdown, no commentary:
{"people":[{"s":"...","role":"patient"}],"dates":[{"s":"...","iso":"2021-09-16"}],"ids":[{"s":"..."}],"addresses":[{"s":"..."}],"contact":[{"s":"..."}],"other":[{"s":"..."}]}
Use empty lists when nothing remains."""

AUDIT_SYSTEM = """You are auditing a de-identified clinical report for leftover PHI.
Masked tokens (PATIENT_1, DOCTOR_1, [ID], [ADDRESS], [BED], [REG_NO],
[TPA], [PHONE], [EMAIL], [URL], [INSURANCE], [DATE], [MONTH], [PERSON],
[OTHER]) are intentional - ignore them.

List every remaining string that could identify a specific person or
their personal data:
- an unmasked personal name (patient, staff, relative)
- an address fragment (house number, street, locality)
- a phone number or e-mail address
- a patient / MR / IP / registration number
- an insurer, company or employer name

"kind": "person" | "address" | "contact" | "id" | "other"
"s" must be copied EXACTLY from the document.

Do NOT list: the hospital or institution name, dates or times in any
form (dates are intentionally kept in shifted form), ages, sex, drugs,
lab values, diagnoses, clinical terms, or generic words.

Reply with JSON only - no markdown, no commentary:
{"leaks":[{"s":"...","kind":"person"}]}
Use {"leaks":[]} when nothing is found."""


def llm_json(url, model, system, user, max_tokens=4096, temperature=0,
             enable_thinking=False):
    """One chat completion that must answer with JSON; return the dict."""
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    content = (data["choices"][0]["message"]["content"] or "").strip()
    m = re.search(r"\{.*\}", content, re.S)   # first { ... last }
    if not m:
        raise ValueError("no JSON in LLM reply: " + content[:200])
    return json.loads(m.group(0))


# ------------------------------------------------------- llm validation

def find_verbatim(haystack, needle):
    """The exact span of needle inside haystack (case- and
    whitespace-flexible), or None."""
    needle = (needle or "").strip()
    if not needle:
        return None
    i = haystack.find(needle)
    if i >= 0:
        return haystack[i:i + len(needle)]
    i = haystack.casefold().find(needle.casefold())
    if i >= 0:
        return haystack[i:i + len(needle)]
    pat = r"\s+".join(re.escape(tok) for tok in needle.split())
    m = re.search(pat, haystack)
    return m.group(0) if m else None


HOSPITAL_RE = re.compile(r"tata\s*medical|\btmc\b|\btatam\b", re.I)
CLINICAL_VALUE_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:mmol/l|mg/dl|mg/ml|mcg|units?|mmhg|mm|cm|sq\s*m|"
    r"ml|g|kg|%|f|c|l|hr|bpm|cycles?)$", re.I)
TOKEN_ONLY_RE = re.compile(r"PATIENT_\d+|DOCTOR_\d+|\[[A-Z_]+\]")


def rejected(s):
    """Strings that are never masked, even if the LLM suggests them."""
    s = (s or "").strip()
    if len(s) < 3:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return True                      # a bare number is not identifying
    if TOKEN_ONLY_RE.fullmatch(s):
        return True                      # already a token
    if HOSPITAL_RE.search(s) and not re.search(r"\d", s):
        return True                      # the facility name is kept on purpose
    if CLINICAL_VALUE_RE.match(s):
        return True
    return False


def date_like(s):
    """True when s looks like a date/time (kept, in shifted form)."""
    s = (s or "").strip()
    if re.fullmatch(r"\d{1,2}([/.])\d{1,2}(?:\1\d{2,4})?", s):
        return True
    if re.fullmatch(r"\d{1,2}[:.]\d{2}(?:\s*[ap]m)?", s, re.I):
        return True                      # a time of day
    month = (r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)"
             r"(?:uary|ch|il|une|uly|ust|ber|ober|vember|ember)?\.?")
    if re.fullmatch(month + r"(?:\s*\(\s*)?\d{2,4}\s*\)?", s, re.I):
        return True
    if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)\b(?:\s+of)?\s+" + month +
                    r"(['\"]?\d{2,4})?", s, re.I):
        return True
    return False


def contact_token(s):
    if "@" in s:
        return "[EMAIL]"
    if re.match(r"https?://", s):
        return "[URL]"
    return "[PHONE]"


KIND_TOKEN = {"person": "[PERSON]", "id": "[ID]", "address": "[ADDRESS]",
              "contact": "[PHONE]", "other": "[OTHER]"}

# boundary guards so a span is only replaced whole, never inside a
# longer number / date / word
GUARDS = {
    "people":  (r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"),
    "dates":   (r"(?<![\d/.])", r"(?![\d/.])"),
    "ids":     (r"(?<![\d/])", r"(?![\d/])"),
    "address": ("", ""),
}


def match_person(batch, s, want_patient):
    """A registered patient/staff entry that s refers to (by
    normalised containment), or None."""
    ns = norm(s)
    if len(ns) < 4:
        return None
    pool = batch.patients if want_patient else batch.staff_map
    for e in pool.values():
        c = e["canon"]
        if ns == c or ns in c or c in ns:
            return e
    return None


def _verbatim_ymd(verbatim):
    """(year, month, day) pinned down by the string itself; None for a
    component the string does not give."""
    v = verbatim.strip()
    m = re.match(r"(\d{1,2})([/.])(\d{1,2})(?:\2(\d{2,4}))?", v)
    if m:
        y = m.group(4)
        yr = (int(y) if len(y) == 4 else 2000 + int(y)) if y else None
        return yr, int(m.group(3)), int(m.group(1))
    month = (r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)"
             r"(?:uary|ch|il|une|uly|ust|ber|ober|vember|ember)?\.?")
    mw = re.search(month, v, re.I)
    if not mw:
        return None, None, None
    i = _MONTH_INDEX.get(mw.group(0).lower())
    mo = i + 1 if i is not None else None
    # report convention: a day sits before the month word ('16th Sep'2021',
    # '16 Sep 2021'); a year after it ('Sep 2020', 'Aug (2019)', 'Sep 21');
    # 'Sep 16, 2021' - a 4-digit year after a 2-digit day - is the one case
    # where both appear after
    after = [r for r in re.finditer(r"['\"]?(\d{2,4})\b", v)
             if r.start() >= mw.end()]
    y4 = [r for r in after if len(r.group(1)) == 4]
    if y4:
        yr = int(y4[0].group(1))
        day2 = next((int(r.group(1)) for r in after
                     if len(r.group(1)) == 2 and r.start() < y4[0].start()),
                    None)
    else:
        two = [r for r in after if len(r.group(1)) == 2]
        yr = 2000 + int(two[0].group(1)) if two else None
        day2 = None
    dm = re.search(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\b(?!\d)", v)
    day = day2
    if day is None and dm and dm.end() <= mw.start():
        day = int(dm.group(1))
    return yr, mo, day


def reconcile_iso(verbatim, iso):
    """The LLM's iso date, cross-checked against the verbatim string:
    where the document pins down a component, the document wins (a
    mis-read iso would shift to the wrong place). Returns 'YYYY-MM-DD'
    / 'YYYY-MM' or None."""
    py, pm, pd = _verbatim_ymd(verbatim)
    if not pm:
        return iso
    ly = ld = None
    if iso:
        p = iso.split("-")
        ly = int(p[0])
        ld = int(p[2]) if len(p) > 2 else None
    y = py or ly
    d = pd or ld
    if not y:
        return None
    if d:
        return "%04d-%02d-%02d" % (y, pm, d)
    return "%04d-%02d" % (y, pm)


def validate_detection(text, det, batch):
    """Validate the LLM detection answer against the document.

    Returns (exact, dates):
      exact - [(verbatim, token, guard)] non-date strings to replace
      dates - [(verbatim, iso)] to shift in the date pass
    New patient/staff entries are registered in batch as a side effect.
    """
    exact, dates = [], []
    for p in det.get("people", []) or []:
        if not isinstance(p, dict):
            continue
        s, role = (p.get("s") or "").strip(), \
            (p.get("role") or "other").lower()
        if rejected(s):
            continue
        v = find_verbatim(text, s)
        if not v:
            continue
        if role == "patient":
            e = match_person(batch, s, True) or batch.patient(s)
            if e:
                exact.append((v, e["token"], "people"))
        elif role == "staff":
            e = match_person(batch, s, False) or batch.staff(s)
            if e:
                exact.append((v, e["token"], "people"))
        else:
            e = (match_person(batch, s, True)
                 or match_person(batch, s, False))
            exact.append((v, e["token"] if e else "[PERSON]", "people"))
    for key, tok in (("ids", "[ID]"), ("other", "[OTHER]")):
        for it in det.get(key, []) or []:
            s = (it.get("s") if isinstance(it, dict) else it) or ""
            s = s.strip()
            if rejected(s):
                continue
            v = find_verbatim(text, s)
            if v:
                exact.append((v, tok, "ids"))
    for it in det.get("addresses", []) or []:
        s = (it.get("s") if isinstance(it, dict) else it) or ""
        s = s.strip()
        if rejected(s):
            continue
        v = find_verbatim(text, s)
        if v:
            exact.append((v, "[ADDRESS]", "address"))
    for it in det.get("contact", []) or []:
        s = (it.get("s") if isinstance(it, dict) else it) or ""
        s = s.strip()
        if rejected(s):
            continue
        v = find_verbatim(text, s)
        if v:
            exact.append((v, contact_token(v), "ids"))
    for it in det.get("dates", []) or []:
        s = (it.get("s") if isinstance(it, dict) else it) or ""
        s = s.strip()
        if rejected(s) or not re.search(r"\d|[A-Za-z]{3}", s):
            continue
        iso = None
        if isinstance(it, dict):
            iso = (it.get("iso") or "").strip() or None
            if iso and not re.fullmatch(r"\d{4}-\d{1,2}(?:-\d{1,2})?", iso):
                iso = None
        v = find_verbatim(text, s)
        if v and not re.search(r"[ap]m\b", v):
            # a bare dd/mm with no year and no month word is ambiguous
            # (could be a measurement) - the rule pass judges those
            if not (MONTH_WORD_RE.search(v) or re.search(r"\d{3,4}", v)):
                continue
            dates.append((v, reconcile_iso(v, iso)))
    return exact, dates


def validate_audit(text, leaks):
    """Validate the LLM audit answer; return [(verbatim, token)]."""
    out = []
    for it in leaks or []:
        if not isinstance(it, dict):
            continue
        s, kind = (it.get("s") or "").strip(), \
            (it.get("kind") or "other").lower()
        if rejected(s) or date_like(s):
            continue
        v = find_verbatim(text, s)
        if not v:
            continue
        tok = contact_token(v) if kind == "contact" \
            else KIND_TOKEN.get(kind, "[OTHER]")
        out.append((v, tok))
    return out


# ------------------------------------------------------------- substitution

# reference year for yearless dd/mm dates (any fixed year works; a leap
# year so 29/2 stays valid)
ANCHOR_YEAR = 2020


def date_repl(m, offset):
    """Replacement string for a DATE_RE match, or None if left as-is."""
    d, sep, mo = int(m.group(1)), m.group(2), int(m.group(3))
    yr = m.group(4)
    if not 1 <= mo <= 12:
        return None
    if yr is None:
        if sep != "/":
            return None          # '15.6 cm' - a number, not a date
        try:
            dt = date(ANCHOR_YEAR, mo, d) + timedelta(days=offset)
        except ValueError:
            return None
        ds = f"{dt.day:02d}" if len(m.group(1)) == 2 else str(dt.day)
        ms = f"{dt.month:02d}" if len(m.group(3)) == 2 else str(dt.month)
        return f"{ds}{sep}{ms}"
    y = int(yr) if len(yr) == 4 else 2000 + int(yr)
    if not 1950 <= y <= 2100:
        return None
    try:
        dt = date(y, mo, d) + timedelta(days=offset)
    except ValueError:
        return None
    ds = f"{dt.day:02d}" if len(m.group(1)) == 2 else str(dt.day)
    ms = f"{dt.month:02d}" if len(m.group(3)) == 2 else str(dt.month)
    ys = f"{dt.year % 100:02d}" if len(yr) == 2 else str(dt.year)
    return f"{ds}{sep}{ms}{sep}{ys}"


def shift_dates(text, offset, counts):
    def repl(m):
        new = date_repl(m, offset)
        if new is None:
            return m.group(0)
        kind = "[DATE]" if new == "[DATE]" else "dates shifted"
        counts[kind] = counts.get(kind, 0) + 1
        return new
    return DATE_RE.sub(repl, text)


def month_year_repl(m, offset):
    """Replacement string for a MONTH_YEAR_RE match, or None."""
    nm, gap, yr = m.group(1), m.group(2), m.group(3)
    idx = _MONTH_INDEX.get(nm.lower())
    if idx is None:
        return None
    y = int(yr) if len(yr) == 4 else 2000 + int(yr)
    if not 1950 <= y <= 2100:
        return None
    dt = date(y, idx + 1, 15) + timedelta(days=offset)
    out = (MONTHS_FULL[dt.month - 1] if len(nm) > 3
           else MONTHS_ABBR[dt.month - 1])
    ys = f"{dt.year % 100:02d}" if len(yr) == 2 else str(dt.year)
    return f"{out} ({ys})" if "(" in gap else f"{out} {ys}"


def shift_month_year(text, offset, counts):
    def repl(m):
        new = month_year_repl(m, offset)
        if new is None:
            return m.group(0)
        counts["months shifted"] = counts.get("months shifted", 0) + 1
        return new
    return MONTH_YEAR_RE.sub(repl, text)


def shift_times(text, offset, counts):
    """Shift every time-of-day (hour, minute, second) per patient.

    The offset is days; derive a (hours, minutes, seconds) delta from it,
    each part in its 1..(base-1) range so no part can ever be a no-op
    and the whole timestamp changes. The hour keeps the original width
    (zero-padded iff the original hour was two digits); a time written
    without seconds stays without seconds."""
    hh, mm, ss = (offset % 23) + 1, (offset % 59) + 1, (offset * 5 % 59) + 1
    total = hh * 3600 + mm * 60 + ss

    def repl(m):
        cur = int(m.group(1)) * 3600 + int(m.group(2)) * 60
        cur += int(m.group(3)) if m.group(3) is not None else 0
        t = (cur + total) % 86400
        h, rem = divmod(t, 3600)
        mn, sec = divmod(rem, 60)
        out = (f"{h:02d}" if len(m.group(1)) == 2 else str(h)) \
              + ":" + f"{mn:02d}"
        if m.group(3) is not None:
            out += ":" + f"{sec:02d}"
        return out

    text, n = TIME_RE.subn(repl, text)
    if n:
        counts["times shifted"] = counts.get("times shifted", 0) + n
    return text


def name_pass(text, batch, counts):
    for p in batch.patients.values():
        for rx in name_regexes(p["words"]):
            text, n = rx.subn(p["token"], text)
            counts[p["token"]] = counts.get(p["token"], 0) + n
    for st in batch.staff_map.values():
        for rx in name_regexes(st["words"]):
            text, n = rx.subn(st["token"], text)
            counts[st["token"]] = counts.get(st["token"], 0) + n
    return text


def rule_pass(text, batch, counts):
    """All rule substitutions except dates (the date pass runs later,
    after the LLM has had a look at the original date strings)."""
    # 1. exact strings (IDs, addresses, beds) - longest first
    for s, tok in sorted(batch.exact, key=lambda e: -len(e[0])):
        n = text.count(s)
        if n:
            text = text.replace(s, tok)
            counts[tok] = counts.get(tok, 0) + n
    # 1b. identifier-shaped strings anywhere (catches narrative IDs)
    text, n = ID_PATTERN_RE.subn("[ID]", text)
    counts["[ID]"] = counts.get("[ID]", 0) + n
    text, n = TPA_RE.subn("[TPA]", text)
    counts["[TPA]"] = counts.get("[TPA]", 0) + n
    # 2. names (patient first, then staff)
    text = name_pass(text, batch, counts)
    # 3. contacts
    text, n = URL_RE.subn("[URL]", text)
    counts["[URL]"] = counts.get("[URL]", 0) + n
    text, n = EMAIL_RE.subn("[EMAIL]", text)
    counts["[EMAIL]"] = counts.get("[EMAIL]", 0) + n
    text, n = PHONE_RE.subn("[PHONE]", text)
    counts["[PHONE]"] = counts.get("[PHONE]", 0) + n
    text, n = REGNO_RE.subn("Regn. No. : [REG_NO]", text)
    counts["[REG_NO]"] = counts.get("[REG_NO]", 0) + n
    text, n = INSURANCE_RE.subn(r"\1: [INSURANCE]", text)
    counts["[INSURANCE]"] = counts.get("[INSURANCE]", 0) + n
    return text


def apply_exacts(text, pairs, counts, audit):
    """Replace exact strings, longest first, with boundary guards.
    pairs: [(span, token, guard_kind)] - audit: appends (span, tok, n)."""
    for span, tok, kind in sorted(pairs, key=lambda e: -len(e[0])):
        pre, post = GUARDS.get(kind, ("", ""))
        rx = re.compile(pre + re.escape(span) + post)
        n = len(rx.findall(text))
        if not n:
            continue
        text = rx.sub(lambda _m, t=tok: t, text)
        counts[tok] = counts.get(tok, 0) + n
        audit.append((span, tok, n))
    return text


def _ordinal(n):
    return str(n) + ("th" if 10 <= n % 100 <= 20
                     else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def format_llm_date(verbatim, iso, offset):
    """Shift an LLM-reported date string while keeping its style.

    Returns the replacement: the shifted date in the original format,
    '[DATE]' when the value cannot be shifted and must be masked whole,
    '[MONTH]' for a bare month word."""
    has_word = any(w.lower() in verbatim.lower()
                   for w in MONTHS_FULL + MONTHS_ABBR)
    parts = (iso or "").split("-")
    if len(parts) < 2:
        return "[MONTH]" if has_word and not re.search(r"\d", verbatim) \
            else "[DATE]"
    try:
        y, mo = int(parts[0]), int(parts[1])
        d = int(parts[2]) if len(parts) > 2 else 15
        if not (1950 <= y <= 2100 and 1 <= mo <= 12):
            raise ValueError
        tgt = date(y, mo, d) + timedelta(days=offset)
    except (ValueError, TypeError):
        return "[DATE]"
    mw = next((w for w in MONTHS_FULL + MONTHS_ABBR
               if w.lower() in verbatim.lower()), None)
    if mw is None:
        m = re.fullmatch(r"\s*(\d{1,2})([/.])(\d{1,2})(?:\2(\d{2,4}))?\s*",
                         verbatim)
        if not m:
            return "[DATE]"
        ds = f"{tgt.day:02d}" if len(m.group(1)) == 2 else str(tgt.day)
        ms = f"{tgt.month:02d}" if len(m.group(3)) == 2 else str(tgt.month)
        out = f"{ds}{m.group(2)}{ms}"
        if m.group(4):
            out += (f"{m.group(2)}{tgt.year % 100:02d}"
                    if len(m.group(4)) == 2 else f"{m.group(2)}{tgt.year}")
        return out
    # word form: optional day, month word, optional year
    dm = re.search(r"(?<!\d)(\d{1,2})(st|nd|rd|th)?\b(?!\d)", verbatim)
    no_day = verbatim
    if dm:
        no_day = verbatim[:dm.start()] + verbatim[dm.end():]
    ym = re.search(r"['\"]?(\d{2,4})\b", no_day)
    if not dm and not ym:
        return "[MONTH]"                 # a bare month word
    out = []
    if dm:
        out.append(_ordinal(tgt.day) if dm.group(2) else str(tgt.day))
    full = mw.lower() in {w.lower() for w in MONTHS_FULL}
    out.append(MONTHS_FULL[tgt.month - 1] if full
               else MONTHS_ABBR[tgt.month - 1])
    if ym:
        ap = verbatim[ym.start()] in "'\""
        if len(ym.group(1)) == 2:
            out.append(("'" if ap else "") + f"{tgt.year % 100:02d}")
        else:
            out.append(str(tgt.year))
    return " ".join(out)


def apply_llm_dates(text, pairs, offset, counts, audit):
    """Replace LLM-reported date strings (longest first).

    Each replacement is parked in a NUL sentinel while the rule date
    passes run, so an already-shifted date cannot be shifted a second
    time; deid_file restores the sentinels afterwards. Returns
    (text, pending) - pending is [(sentinel, replacement)]."""
    pending = []
    for i, (verbatim, iso) in enumerate(
            sorted(pairs, key=lambda e: -len(e[0]))):
        repl = format_llm_date(verbatim, iso, offset)
        if repl is None or verbatim not in text:
            continue
        n = text.count(verbatim)
        sent = "\x00LD%d\x00" % i
        text = text.replace(verbatim, sent)
        pending.append((sent, repl))
        kind = "[DATE]" if repl == "[DATE]" else \
            "[MONTH]" if repl == "[MONTH]" else "dates shifted"
        counts[kind] = counts.get(kind, 0) + n
        audit.append((verbatim, repl, n))
    return text, pending


# ------------------------------------------------------------ one file

def deid_file(orig, batch, offset, use_llm, llm_call):
    """De-identify one file.

    Returns (out, counts, audit_entries, llm_summary, error); error is
    None when the file passed the LLM detection stage (the residual
    check and the audit run in run())."""
    counts, audit_entries, pending = {}, [], []
    text = rule_pass(orig, batch, counts)
    summary = None
    if use_llm:
        try:
            det = llm_call(DETECT_SYSTEM, text)
        except Exception as e:
            return None, counts, audit_entries, None, f"LLM detection failed: {e}"
        n_p = len(batch.patients)
        n_s = len(batch.staff_map)
        exact, dates = validate_detection(text, det, batch)
        for p in list(batch.patients.values())[n_p:]:
            print(f"  llm: {p['token']} <- <value withheld>")
        for st in list(batch.staff_map.values())[n_s:]:
            print(f"  llm: {st['token']} <- <staff name withheld>")
        text = apply_exacts(text, exact, counts, audit_entries)
        if exact or dates:
            summary = (f"llm: {len(exact)} string(s) + {len(dates)} date(s) "
                       "handled")
        text, pending = apply_llm_dates(text, dates, offset, counts,
                                        audit_entries)
    # rule dates (catch everything the LLM did not list)
    text = shift_dates(text, offset, counts)
    text = shift_month_year(text, offset, counts)
    text, n = MONTH_BARE_RE.subn("[MONTH]", text)
    counts["[MONTH]"] = counts.get("[MONTH]", 0) + n
    for sent, repl in pending:     # restore LLM dates after the rule passes
        text = text.replace(sent, repl)
    # times last, so times inside restored LLM dates are shifted too
    text = shift_times(text, offset, counts)
    return text, counts, audit_entries, summary, None


# ----------------------------------------------------------- residual check

def residual_check(orig, out, batch, extra_probes=(), offset=0,
                   produced=()):
    """Re-scan the de-identified text for every original value."""
    probes = set()
    for s, _ in batch.exact:
        probes.add(s)
    for p in batch.patients.values():
        probes.add(" ".join(p["words"]))
        probes.update(w for w in p["words"] if len(w) >= 4)
    for st in batch.staff_map.values():
        probes.add(" ".join(st["words"]))
        probes.update(w for w in st["words"] if len(w) >= 4)
    for m in DATE_RE.finditer(orig):        # only matches that will change
        if date_repl(m, 0) is not None:
            probes.add(m.group(0))
    for m in MONTH_YEAR_RE.finditer(orig):
        y = m.group(3)
        if 1950 <= (int(y) if len(y) == 4 else 2000 + int(y)) <= 2100:
            probes.add(m.group(0))
    for rx in (EMAIL_RE, URL_RE, PHONE_RE, REGNO_RE, ID_PATTERN_RE, TPA_RE):
        probes.update(m.group(0) for m in rx.finditer(orig))
    probes.update(p for p in extra_probes if len(p) >= 3)
    bare_months = {m.group(0) for m in MONTH_BARE_RE.finditer(orig)}
    # values the substitution itself produced (e.g. a shifted date that
    # happens to equal another original date) cannot be leaks - every
    # original occurrence of the probe was replaced by construction
    made = {s.lower() for s in produced}
    for m in DATE_RE.finditer(orig):
        r = date_repl(m, offset)
        if r and r != m.group(0):
            made.add(r.lower())
    for m in MONTH_YEAR_RE.finditer(orig):
        r = month_year_repl(m, offset)
        if r and r != m.group(0):
            made.add(r.lower())
    hits = []
    for probe in sorted(probes, key=len, reverse=True):
        if len(probe) < 3 or probe.lower() in made:
            continue
        for i, line in enumerate(out.splitlines(), 1):
            if probe.lower() in line.lower():
                hits.append((probe, i, line.strip()))
    # a bare month only leaks if it still stands alone; "May 2021" in the
    # output is a shifted month+year, not the original bare reference
    for probe in sorted(bare_months):
        if len(probe) < 3:
            continue
        rx = re.compile(r"\b" + re.escape(probe)
                        + r"\b(?!\s*(?:\(\s*)?\d{2,4})", re.I)
        for i, line in enumerate(out.splitlines(), 1):
            if rx.search(line):
                hits.append((probe, i, line.strip()))
    return hits


# ------------------------------------------------------------------ audit

def write_audit_file(path, name, orig, batch, offset, audit_entries):
    """Write the opt-in re-identification key for one file."""
    rows = {}

    def add(original, masked, n=1):
        if original and len(original) >= 3:
            rows[(original, masked)] = rows.get((original, masked), 0) + n

    for s, tok in batch.exact:
        if s in orig:
            add(s, tok, orig.count(s))
    for pool in (batch.patients.values(), batch.staff_map.values()):
        for e in pool:
            for rx in name_regexes(e["words"]):
                for m in set(rx.findall(orig)):
                    add(m, e["token"], orig.count(m))
    for m in DATE_RE.finditer(orig):
        r = date_repl(m, offset)
        if r:
            add(m.group(0), r)
    for m in MONTH_YEAR_RE.finditer(orig):
        r = month_year_repl(m, offset)
        if r:
            add(m.group(0), r)
    for m in MONTH_BARE_RE.finditer(orig):
        add(m.group(0), "[MONTH]")
    for m in ID_PATTERN_RE.finditer(orig):
        add(m.group(0), "[ID]")
    for m in TPA_RE.finditer(orig):
        add(m.group(0), "[TPA]")
    for m in REGNO_RE.finditer(orig):
        add(m.group(0), "Regn. No. : [REG_NO]")
    for rx, tok in ((EMAIL_RE, "[EMAIL]"), (URL_RE, "[URL]"),
                    (PHONE_RE, "[PHONE]")):
        for m in set(rx.findall(orig)):
            add(m, tok)
    for s, tok, n in audit_entries:
        add(s, tok, n)

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Re-identification key: {name}\n\n")
        f.write("SENSITIVE: maps the masked tokens back to the original "
                "values.\nKeep this file on this machine only; delete it "
                "after review.\n\n")
        f.write("| Original | Masked as | Times |\n")
        f.write("| --- | --- | --- |\n")
        for (orig_s, tok), n in sorted(rows.items(),
                                       key=lambda e: -len(e[0][0])):
            f.write(f"| {orig_s} | {tok} | {n} |\n")


# ----------------------------------------------------------------------- run

def run(src_dir=OUTPUT_DIR, deid_dir=DEID_DIR, use_llm=False, audit=False):
    mds = sorted(glob.glob(os.path.join(src_dir, "*.md")))
    if not mds:
        print(f"no .md files in '{src_dir}/' - run pdf_to_md.py first")
        return [], []
    batch = DeidBatch()
    docs = []
    for p in mds:
        with open(p, encoding="utf-8") as f:
            docs.append((p, f.read()))
    for _, t in docs:
        extract(t, batch)

    llm = load_llm_config() if use_llm else None
    llm_call = (lambda s, u: llm_json(llm["url"], llm["model"], s, u,
                                      temperature=llm["temperature"],
                                      enable_thinking=llm["enable_thinking"])) \
        if use_llm else None
    if use_llm:
        print(f"LLM: {llm['url']} model={llm['model']!r} "
              f"temperature={llm['temperature']} "
              f"thinking={llm['enable_thinking']}")
    llm_down = False

    print("\n=== de-identify batch ==="
          + ("  [rules + LLM detector]" if use_llm else "  [rules]"))
    for p in batch.patients.values():
        print(f"  {p['token']}: date offset +{p['offset']} days")
    for s in batch.staff_map.values():
        print(f"  {s['token']}: <staff name withheld>")
    for s, tok in batch.exact:
        print(f"  {tok}: <value withheld>")

    os.makedirs(deid_dir, exist_ok=True)
    written, refused = [], []
    for p, t in docs:
        name = os.path.basename(p)
        print(f"\n=== {name} ===")
        if use_llm and llm_down:
            refused.append(name)
            print(f"  LLM layer unavailable - {name} NOT written "
                  "(fail-closed)")
            continue
        out, counts, audit_entries, summary, err = deid_file(
            t, batch, offset_for(t, batch), use_llm, llm_call)
        if err:
            llm_down = True
            refused.append(name)
            print(f"  {err} - {name} NOT written (fail-closed)")
            print("  run 'python deid.py' without --llm if rules-only "
                  "output is acceptable")
            continue
        if summary:
            print(f"  {summary}")
        hits = residual_check(t, out, batch,
                              extra_probes=[s for s, _, _ in audit_entries],
                              offset=offset_for(t, batch),
                              produced=[r for _, r, _ in audit_entries])
        audit_blocked = None
        if use_llm:
            try:
                valid = validate_audit(out, llm_call(AUDIT_SYSTEM, out)
                                       .get("leaks"))
                if valid:                       # one repair round, then re-audit
                    out = apply_exacts(out, [(v, tok, "ids")
                                             for v, tok in valid],
                                       counts, audit_entries)
                    valid = validate_audit(out, llm_call(AUDIT_SYSTEM, out)
                                           .get("leaks"))
                    if valid:
                        audit_blocked = valid
            except Exception as e:
                audit_blocked = [("", f"[audit failed: {e}]")]
        if hits or audit_blocked:
            refused.append(name)
            print(f"  NOT WRITTEN (fail-closed)")
            for probe, i, line in hits[:10]:
                print(f"    residual line {i}: {probe!r} in {line[:90]!r}")
            for v, tok in (audit_blocked or []):
                print(f"    audit: {tok!r} left unmasked: {v!r}")
            continue
        out_path = os.path.join(deid_dir, name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
        written.append(name)
        if audit:
            key_path = os.path.join(deid_dir, name + ".audit.md")
            write_audit_file(key_path, name, t, batch,
                             offset_for(t, batch), audit_entries)
            print(f"wrote {key_path}  (re-identification key - keep "
                  "private, delete after review)")
        print(f"wrote {out_path}")
        for k in sorted(counts):
            print(f"  {k:<16} {counts[k]}")
        print("  residual check: clean"
              + (" | llm audit: clean" if use_llm else ""))
    print(f"\nbatch done: {len(written)} written"
          + (f", {len(refused)} refused: {', '.join(refused)}"
             if refused else ""))
    return written, refused


def offset_for(orig, batch):
    cands = [p for p in batch.patients.values()
             if " ".join(p["words"]).lower() in orig.lower()]
    p = cands[0] if cands else next(iter(batch.patients.values()))
    return p["offset"]


# -------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description="De-identify the Markdown reports in outputs/.")
    ap.add_argument("--llm", action="store_true",
                    help="also use the local LLM detector + audit "
                         "(endpoint and model from config.json)")
    ap.add_argument("--audit", action="store_true",
                    help="write the re-identification key files "
                         "(*.audit.md) - sensitive, delete after review")
    ap.add_argument("--src-dir", default=OUTPUT_DIR)
    ap.add_argument("--deid-dir", default=DEID_DIR)
    args = ap.parse_args()
    run(src_dir=args.src_dir, deid_dir=args.deid_dir, use_llm=args.llm,
        audit=args.audit)


if __name__ == "__main__":
    main()
