# PDF → Markdown Report Converter

Converts clinic-report PDFs into clean, well-structured Markdown files that are
easy for both humans and language models to read.

The converter is **generic and template-free**: section headings, field labels,
and values are all inferred from each PDF's own layout. Nothing is hardcoded to
a specific report type, so a new report form in the same family converts with
**no code changes**.

Each `*.pdf` in `inputs/` becomes a matching `outputs/<name>.md`.

## What you get

A Markdown file with a title, the hospital letterhead, a header information
table, section headings, field tables, and narrative bullet points:

```markdown
# Department of Radiology

> **Tata Medical Center**

| Field | Value |
| --- | --- |
| MR Number | MR/**/****** |
| Patient Name | Mr John Dao |
| Lab Name | ULTRASONOGRAPHY |
| Diagnosis | Colon.Adenocarcinoma, NOS.Ascending colon pT4aN2a |

## USG WHOLE ABDOMEN REMARKS

- Procedure performed on: 08.11.2022 11:15
- Liver is mildly enlarged (15.6 cm) in size, normal in echotexture and outline. ...

## Impression

- Mild hepatomegaly
- Splenomegaly
```

Long narratives that wrap across printed lines are joined back into single
bullets; multi-line lab results become field tables; the doctor's signature
block is preserved at the end.

## Requirements

- Python 3 (3.12 tested)
- Three packages, pinned in `requirements.txt`:

  | Package | Version | Purpose |
  |---|---|---|
  | `cactus-compute` | 4.3.1 | Cactus Compute SDK — provides the Mirage OCR model (used only for the letterhead and scanned-page fallback) |
  | `pymupdf` | 2.0 | Reads the PDF text layer with font, bold/italic and position data |
  | `pillow` | 13.0.0 | Image handling for the OCR steps |

`run.bat` / `run.sh` create the app's own virtual environment in `.venv/`
on first run, install `requirements.txt` into it, and then execute the
pipeline inside that environment — you normally never install anything by
hand. To set the environment up manually:

```sh
python -m venv .venv
.venv\Scripts\activate        # Windows  (use .venv/bin/activate on Ubuntu)
pip install -r requirements.txt
```

If your Cactus Compute setup requires authentication, configure it once per
their documentation before running.

## Usage

1. **Add your PDFs** — copy any number of report PDFs into the `inputs/` folder.
2. **Run the converter**:

   ```sh
   python pdf_to_md.py
   ```

   It processes every `*.pdf` in `inputs/` in turn and prints a short
   progress log (`=== file ===`, `letterhead = ...`, `wrote ...`).
   Expect a few seconds to ~1 minute per PDF (the letterhead OCR call is the
   slowest step).
3. **Collect the results** — each PDF produces `outputs/<same name>.md`.
   Existing output files are overwritten on re-runs.

That's it. To convert new reports, just drop the PDFs in `inputs/` and re-run.

### One-click pipeline (Windows / Ubuntu)

`run.bat` (Windows) and `run.sh` (Ubuntu/Linux) drive the whole pipeline in
one step: convert every PDF, de-identify it (local LLM on, fail-closed), then
delete the original `outputs/*.md` files that were safely replaced by a
de-identified copy. On first run they create the app's virtual environment in
`.venv/` and install `requirements.txt` into it; every run — first or later —
executes inside that environment. The source PDFs in `inputs/` are
**never touched**:

```sh
run.bat               # Windows: double-click it, or run from a terminal
./run.sh              # Ubuntu:  (or: sh run.sh if not executable)
```

The same flags work with `python run_pipeline.py` directly:

| Flag | Effect |
|---|---|
| `--no-llm` | rules-only deid (no local LLM) |
| `--audit` | also write the sensitive `*.audit.md` re-identification keys |
| `--keep` | do **not** delete the original `outputs/*.md` files |
| `--prune` | delete outputs (original + deid + audit) for PDFs no longer in `inputs/` |

After a successful run, `outputs/` holds only `deid/`. A file that is
refused (fail-closed) keeps its original in place for manual review. Note
that `python deid.py` on its own needs the original `outputs/*.md` files to
exist — after the pipeline has deleted them, re-run the pipeline (or
`pdf_to_md.py` first) rather than `deid.py` alone.

### De-identifying patient data (optional)

The generated Markdown files contain the patient's name, MR/IP numbers,
address, bed, doctor names, and dates. If you want to share or model on the
reports without exposing personally identifiable information (PHI), run the
de-identifier:

```sh
python deid.py                  # rules only (fast, offline)
python deid.py --llm            # + local LLM detection and audit
python deid.py --llm --audit    # also write re-identification key files
```

or do both steps at once:

```sh
python pdf_to_md.py --deid          # convert, then de-identify (rules)
python pdf_to_md.py --deid --llm    # convert, then de-identify with the LLM
```

The source PDFs and the original `outputs/*.md` files are **never touched** —
de-identified copies are written to `outputs/deid/<same name>.md`. The same
patient in different reports gets the **same** pseudonym and the **same**
date offset, so cross-report consistency is preserved. The token→value
mapping is only ever kept in memory during the run; it is never written to
disk.

By default the de-identifier is rules-only (fast, offline). With `--llm` a
local Qwen model (served by SGLang) re-reads the rule-processed text and
proposes any remaining identifying strings — relatives' names, oddly-formatted
dates, address fragments. The endpoint, model name, temperature and
thinking-mode are read from the `LLM_URL` / `LLM_MODEL` / `LLM_TEMPERATURE`
/ `LLM_ENABLE_THINKING` environment variables, then a `.env` file (copy
`.env.example` to `.env` for machine-local settings), then `config.json`
(the `"llm"` section: `url`, `model`, `temperature`, `enable_thinking`) —
highest wins, and `url` and `model` must be set in at least one source.
Every
proposal must exist verbatim in the document or it is dropped, and a second
LLM call audits the finished file: if anything is left unmasked, the file is
**not written** (fail-closed, as when the LLM server is unreachable).

With `--audit` a re-identification key (`outputs/deid/<name>.audit.md`) is
written next to each de-identified file, mapping tokens back to the original
values. These files are sensitive — keep them on this machine and delete
them after review.

| Sensitive data | Replaced with |
|---|---|
| Patient name (any form: `Mrs. Mr. X Y`, `X Y`, `Mr X` …) | `PATIENT_1`, `PATIENT_2`, … |
| Doctor / staff name | `DOCTOR_1`, … (role, department and degrees are kept) |
| MR no., IP/OP no., patient no., test order no. | `[ID]` |
| Home address | `[ADDRESS]` |
| Bed / ward location | `[BED]` |
| Registration no. (e.g. APMC/…) | `[REG_NO]` |
| Insurance / employment identifier | `[INSURANCE]` |
| Email / phone / report URL | `[EMAIL]` / `[PHONE]` / `[URL]` |
| TPA (insurer) name | `[TPA]` |
| Any date | same date shifted by a **fixed per-patient offset** (deterministic, so dates stay consistent across reports). Yearless `dd/mm` dates (e.g. `CEA (14/10)`) are shifted the same way on a fixed reference year, keeping the bare day/month form |
| Any time of day (e.g. `11:39`, `09:38:27`) | hour, minute and second each shifted by a **fixed per-patient delta** derived from the same offset (every part non-zero, so the whole timestamp changes); times without seconds stay without seconds |
| Month + year (e.g. `Nov (2021)`) | shifted the same way |
| Bare month (e.g. `in May`) | `[MONTH]` |

Age, sex, diagnosis, and all clinical values are **not** masked (they are
needed to read the report); the facility name is kept as well.

Because the checker only re-probes entities it has already registered, give
the de-id output a quick once-over when you add a new report family — the
sweep rules (ID patterns, TPA names, registration numbers, narrative doctor
mentions) are the backstop, but manual review is the last line of defense.

### How de-identification works (`deid.py`)

A two-layer text transformation over the Markdown (the rule layer is pure
standard library; the LLM layer is optional):

1. **Pass 1 — register entities.** Every file's header table is read for the
   known labels (Name, MR No., Address, Bed, Admitting Doctor, …), the
   signature block after each `---` is parsed into a doctor's name + degrees,
   and narrative mentions (`Dr. X Y (Department)`, `Admitting Doctor - X Y`)
   are picked up as staff too.
2. **Pass 2 — substitute.** Exact strings (longest first) → ID/TPA pattern
   sweeps → patient names → staff names → URLs/emails/phones/reg-nos. With
   `--llm`, the local model's proposals are applied next; its date proposals
   are cross-checked against the string itself (the document wins over a
   mis-read ISO date) and each shifted date is shielded so the date passes
   below cannot shift it a second time.
3. **Pass 3 — dates and times.** Dates in any `dd/mm/yy(yyyy)` form (yearless
   `dd/mm` included, shifted on a fixed reference year) → month+year →
   bare months, each shifted by the patient's offset; then times of day
   (24 h form, `am/pm` times excluded) get their hour, minute and second
   shifted by a derived per-patient delta. The date offset is derived from
   a hash of the patient's name, so all of it is stable across re-runs.
4. **Residual check.** After substitution, every registered entity (and
   every LLM-proposed string) is searched for again in the output; any hit
   is reported instead of written out. With `--llm`, the LLM audit must also
   come back clean before a file is written.

## How it works

The pipeline is split across three files, one per responsibility:

| File | Role |
|---|---|
| `md_text.py` | Reads the PDF text layer (PyMuPDF) and builds the list of structured blocks — all geometry, field extraction and post-processing. Pure standard library, no OCR. |
| `md_ocr.py` | The two Mirage OCR steps: the letterhead read and the scanned-page fallback. |
| `pdf_to_md.py` | Entry point — assembles the blocks into Markdown, runs the batch, hands off to `deid.py` when asked. |

How `pdf_to_md.py` drives the other two:

1. **Text extraction (PyMuPDF, in `md_text.py`).** Every text span is read with its font size, bold/italic flags, and x/y position. This geometry is the main signal — no OCR is needed for the report body.
2. **Lines and fields.** Spans are clustered into visual lines. Labels and values are paired three ways: `label : value` on one line (a colon acting as separator — time colons like `16:34:18` and narrative colons like `c/o:` are never treated as separators), a value sitting to the right of a bold label, or a value on the line directly below a short bold label.
3. **Structure.** An all-bold line in the page-1 title band becomes the `#` title. Repeated all-caps bold header lines (MR number, name, date …) are detected once and emitted as a single `| Field | Value |` table, deduplicated across pages. Bold section headers become `##` headings. Everything else is narrative.
4. **Cleanup passes.** Wrapped narrative lines are joined back into single bullets, value continuation lines are absorbed into their field, and repeated per-page header blocks are dropped after the first occurrence.
5. **Letterhead (Mirage OCR, in `md_ocr.py`).** The hospital name in the top logo band is not part of the text layer, so the top band of page 1 is rendered and read with `vision.describe(sections=["text"])`, then cleaned up (word splitting, retry, best-candidate ranking).
6. **Scanned-page fallback (Mirage OCR, in `md_ocr.py`).** If a page has almost no usable text layer (a scan), its strips are OCR'd as a best-effort fallback.
7. **Assembly (in `pdf_to_md.py`).** Headings → `##`, field pairs → `| Field | Value |` tables, narrative → `- ` bullets, signature lines → a `---` separated block.

## Tuning

- `DEBUG = True` at the top of `md_text.py` prints per-line decisions; set it
  to `False` for quiet batch runs.
- The geometric thresholds (`LINE_TOL`, `LABEL_SIZE`, `VALUE_GAP`, `ABSORB_DY`,
  …) are plain constants at the top of `md_text.py` (text-layer geometry) and
  `md_ocr.py` (OCR render/strip geometry), in PDF points — adjust them if you
  adopt a report family with very different spacing.

## Known limitations

- **Letterhead quality varies.** Mirage OCR of the logo band is
  non-deterministic, so the `> **…**` letterhead line may differ slightly
  between runs (e.g. `Tata Medical Center` vs `TATA MEDICAL CENTER`). The
  report body itself always names the institution, so this does not affect
  downstream model understanding.
- **Target PDFs.** Designed for digitally-native reports (text layer present,
  like the Tata Medical Center form family). Purely scanned/image PDFs are
  handled by the OCR fallback and will be less precise.
- **Faithful, not editorial.** Typos or odd values present in the source PDF
  (e.g. a bare date on its own line) are carried through as-is rather than
  guessed at.

## Project layout

```
cactus-compute/
├── run.bat           # Windows one-click wrapper
├── run.sh            # Ubuntu/Linux one-click wrapper
├── run_pipeline.py   # one-click: convert + deid + delete replaced originals
├── requirements.txt  # pinned package versions
├── config.json       # LLM endpoint / model / temperature / thinking-mode
├── .env.example      # copy to .env to override the LLM settings per machine
├── pdf_to_md.py      # entry point: assembly + batch runner
├── md_text.py        # PDF text layer -> structured blocks (no OCR)
├── md_ocr.py         # Mirage OCR: letterhead + scanned-page fallback
├── deid.py           # optional PHI de-identifier for the generated .md files
├── inputs/           # put *.pdf files here
└── outputs/          # generated *.md files appear here
    └── deid/         # de-identified copies (+ *.audit.md keys, if --audit)
```
