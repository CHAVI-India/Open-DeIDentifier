"""One-click pipeline: inputs/*.pdf -> outputs/deid/*.md (de-identified).

  1. convert  every inputs/*.pdf   -> outputs/<name>.md        (pdf_to_md)
  2. deid     every outputs/*.md   -> outputs/deid/<name>.md   (deid,
             fail-closed: a file is written only when its residual check
             and, with the LLM on, the LLM audit come back clean)
  3. cleanup  the original outputs/<name>.md is deleted for every file
             that step 2 wrote. Source PDFs are never touched.

The local LLM (SGLang) is used by default; --no-llm switches to the
rules-only layer. If the LLM server is unreachable nothing is written
and nothing is deleted (fail-closed).

Usage:
  python run_pipeline.py                convert + deid (LLM) + cleanup
  python run_pipeline.py --no-llm       rules-only deid
  python run_pipeline.py --audit        also write *.audit.md keys
  python run_pipeline.py --keep         don't delete the original .md
  python run_pipeline.py --prune        drop outputs for PDFs no longer
                                        present in inputs/
"""

import argparse
import os
import sys


def prune_stale(inputs_dir, out_dir, deid_dir):
    """Delete original/deid/audit outputs whose source PDF is gone.

    Returns the list of removed paths."""
    have = {os.path.splitext(f)[0] + ".md"
            for f in os.listdir(inputs_dir)
            if f.lower().endswith(".pdf")}
    pruned = []
    for d in (out_dir, deid_dir):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.endswith(".md"):
                continue  # skip the deid/ subdirectory and anything non-md
            base = f[:-len(".audit.md")] if f.endswith(".audit.md") else f
            if base not in have:
                p = os.path.join(d, f)
                os.remove(p)
                pruned.append(p)
    return pruned


def main():
    ap = argparse.ArgumentParser(
        description="One-click pipeline: convert PDFs, de-identify, "
                    "then delete the originals that were safely replaced.")
    ap.add_argument("--no-llm", action="store_true",
                    help="rules-only deid (no local LLM; LLM settings "
                         "come from .env / config.json)")
    ap.add_argument("--audit", action="store_true",
                    help="also write *.audit.md re-identification keys")
    ap.add_argument("--keep", action="store_true",
                    help="keep the original outputs/*.md after deid")
    ap.add_argument("--prune", action="store_true",
                    help="delete outputs for PDFs no longer in inputs/")
    args = ap.parse_args()

    import deid
    import pdf_to_md

    # ------------------------------------------------------------ 1. convert
    print("=" * 64)
    print("step 1/3: convert  (inputs/*.pdf -> outputs/*.md)")
    print("=" * 64)
    ok, failed = pdf_to_md.convert_all()
    if not ok:
        print("\nnothing converted - nothing to de-identify. Aborting.")
        return 1

    # ---------------------------------------------------------------- 2. deid
    print("=" * 64)
    print("step 2/3: de-identify  (outputs/*.md -> outputs/deid/*.md)"
          f"  [{'rules only' if args.no_llm else 'rules + local LLM'}]")
    print("=" * 64)
    written, refused = deid.run(
        use_llm=not args.no_llm, audit=args.audit)

    # --------------------------------------------------------------- 3. cleanup
    if args.prune:
        pruned = prune_stale(pdf_to_md.INPUT_DIR, pdf_to_md.OUTPUT_DIR,
                             deid.DEID_DIR)
        for p in pruned:
            print(f"pruned {p}  (source PDF no longer in inputs/)")

    removed, kept = [], []
    if not args.keep and written:
        for name in written:
            orig = os.path.join(pdf_to_md.OUTPUT_DIR, name)
            deid_out = os.path.join(deid.DEID_DIR, name)
            if os.path.isfile(deid_out) and os.path.isfile(orig):
                os.remove(orig)
                removed.append(name)
            else:
                kept.append(name)
        for n in removed:
            print(f"removed original outputs/{n}  "
                  f"(de-identified copy in {deid.DEID_DIR}/)")
    if kept:
        print("kept original(s): " + ", ".join("outputs/" + n for n in kept))
    if args.keep:
        print("keeping original outputs/*.md  (--keep)")

    # --------------------------------------------------------------- summary
    print()
    print("pipeline done:")
    print(f"  converted       {len(ok)}"
          + (f"  ({', '.join(ok)})" if len(ok) <= 6 else ""))
    if failed:
        print(f"  convert failed {len(failed)}  ({', '.join(failed)})")
    print(f"  de-identified   {len(written)}")
    if refused:
        print(f"  deid refused   {len(refused)}  ({', '.join(refused)}) "
              "- originals kept, review required")
    if removed:
        print(f"  originals removed {len(removed)}")
    print("  source PDFs in inputs/ were not touched")
    return 1 if (failed or refused) else 0


if __name__ == "__main__":
    sys.exit(main())
