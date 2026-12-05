"""Compare two runs of rerun_eval.py question by question.

    python diff_eval_runs.py                                   # eval_rerun_results.json vs eval_rerun_results_v2.json
    python diff_eval_runs.py OLD.json NEW.json [--out FILE.md]

Flags EVERY question whose answer text changed at all (exact string comparison,
not just the questions that were targeted by a fix), shows a word-level diff for
each, and lists the unchanged ones. Also reports error-status changes. No
grading - "changed" says nothing about better or worse.
"""
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, {r["number"]: r for r in data["results"]}


def word_diff(old, new):
    """Inline word diff: [-removed-] {+added+}."""
    a, b = old.split(), new.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            words = a[i1:i2]
            out.append(" ".join(words) if len(words) <= 12 else " ".join(words[:5]) + " … " + " ".join(words[-5:]))
        if op in ("delete", "replace"):
            out.append("[-" + " ".join(a[i1:i2]) + "-]")
        if op in ("insert", "replace"):
            out.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(out)


def main():
    argv = sys.argv[1:]
    out_path = None
    if "--out" in argv:
        i = argv.index("--out")
        out_path = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    old_path = Path(argv[0]) if argv else ROOT / "eval_rerun_results.json"
    new_path = Path(argv[1]) if len(argv) > 1 else ROOT / "eval_rerun_results_v2.json"
    old_meta, old = load(old_path)
    new_meta, new = load(new_path)

    lines = [f"# Eval diff: {old_path.name} ({old_meta.get('run_at')}) -> {new_path.name} ({new_meta.get('run_at')})", ""]
    changed, unchanged = [], []
    for n in sorted(set(old) | set(new)):
        o, w = old.get(n), new.get(n)
        if not o or not w:
            changed.append(n)
            lines += [f"## Q{n} - only in {'new' if w else 'old'} run", ""]
            continue
        if o["question"] != w["question"]:
            lines += [f"## Q{n} - QUESTION TEXT DIFFERS between runs", ""]
        oa, wa = o["answer"] or "", w["answer"] or ""
        if oa == wa and o["error"] == w["error"]:
            unchanged.append(n)
            continue
        changed.append(n)
        similarity = difflib.SequenceMatcher(a=oa.split(), b=wa.split(), autojunk=False).ratio()
        lines += [f"## Q{n} - CHANGED (word similarity {similarity:.0%})", "", f"**Q:** {w['question']}", ""]
        if o["error"] != w["error"]:
            lines += [f"- error: `{o['error']}` -> `{w['error']}`"]
        lines += [f"- time: {o['seconds']} s -> {w['seconds']} s", "",
                  "**Old:** " + " ".join(oa.split()), "", "**New:** " + " ".join(wa.split()), "",
                  "**Diff:** " + word_diff(oa, wa), ""]
    summary = [f"Changed: {len(changed)} of {len(set(old) | set(new))} - "
               + (", ".join(f"Q{n}" for n in changed) if changed else "none"),
               f"Unchanged (identical text): {len(unchanged)} - "
               + (", ".join(f"Q{n}" for n in unchanged) if unchanged else "none"), ""]
    text = "\n".join(lines[:2] + summary + lines[2:])
    print(text)
    if out_path:
        out_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
