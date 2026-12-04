"""Regression check for fee answers, every programme.

    python check_fees.py          # deterministic checks only (no API calls)
    python check_fees.py --live   # also asks the model (needs GROQ_API_KEY), 2 runs each

Fee answers went wrong in three ways: the model CALCULATED totals the
documents never print (MIS "11,124 BD over four years"; Bachelor in Law
"92.700 x 135 = 12,514.5 BD"), BORROWED another programme's figures (the
Arabic-taught Bachelor in Law got the LLB's 160 BD x 147; Accounting got
BAF's scholarship tier), or dropped part of a fee table (LLB: first year
only). The live check fails on any BD amount that appears nowhere in the
documents, on another programme's figures, or on a missing figure.
"""
import json
import os
import re
import sys

import retrieve as r

failures = []


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    import chat
    print("Fee lines per programme")
    expect = {
        "How much does the Bachelor in Management Information Systems cost?": ["Bachelor in Management Information Systems"],
        "How much does the Bachelor in Accounting cost?": ["Bachelor in Accounting"],
        "Bachelor in Accounting and Finance fees": ["Bachelor in Accounting and Finance"],
        "How much does the Bachelor in Law cost?": ["Bachelor in Law (Arabic-taught)"],
        "Master of Computer Science tuition": ["Master in Computer Science"],
        "Interior design vs graphic design fees": ["Bachelor in Interior Design", "Bachelor in Graphic Design"],
        "How much does the LLB (Hons) Law cost?": [],  # handled by dual_award_fee_rows
        "Bachelor of Computer Science Cyber Security Track fees": [],  # fee table doesn't list the tracks
        "What are the entry requirements for MIS?": [],  # not a fee question
    }
    for question, labels in expect.items():
        got = [label for label, *_ in r.programme_fee_lines(question)]
        check(got == labels, f"{question!r} -> {labels} (got {got})")
    print("PhD fee rows (PhD-Programme-Fees-ASU-Website.txt)")
    ba_acc, law_pair = "PhD in Business Administration", "PhD in Public Law"
    phd_expect = {
        "How much does the PhD in Business Administration cost?": ["PhD in Business Administration"],
        "What are the fees for the PhD in Accounting?": ["PhD in Accounting"],
        "How much is the PhD in Public Law?": ["PhD in Public Law"],
        "PhD in Private Law tuition": ["PhD in Private Law"],
        "Is the PhD in law expensive?": ["PhD in Public Law", "PhD in Private Law"],
        "How much do ASU's PhD programmes cost?": ["PhD in Business Administration", "PhD in Accounting",
                                                   "PhD in Public Law", "PhD in Private Law"],
        "What are the PhD in Accounting entry requirements?": [],  # not a fee question
    }
    for question, names in phd_expect.items():
        got = r.phd_fee_lines(question)
        check(list(got) == names and all(len(rows) == 5 for rows in got.values()),
              f"{question!r} -> {names}, 5 rows each (got { {k: len(v) for k, v in got.items()} })")
    for question in ("How much does the PhD in Business Administration cost?", "What are the fees for the PhD in Accounting?"):
        check(not r.programme_fee_lines(question), f"{question!r}: no Bachelor fee lines attached")
    fees = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith("PhD-Programme-Fees"))
    def figures(name):
        return " ".join(line for line in fees.splitlines() if line.startswith(name + " - "))
    for name, rate, after, pct in (("PhD in Business Administration", 400, 320, 20), ("PhD in Accounting", 400, 320, 20),
                                   ("PhD in Public Law", 350, 315, 10), ("PhD in Private Law", 350, 315, 10)):
        text = figures(name).replace(",", "")
        total_before, total_after = rate * 54 + 350 * 6, after * 54 + 350 * 5
        want = [f"{rate} BHD per credit hour", f"{after} BHD per credit hour", f"{pct}%", str(rate * 54), str(after * 54),
                "2100", "1750", str(total_before), str(total_after), "130 BHD", str(total_after - 130)]
        check(after == rate * (100 - pct) // 100 and all(w in text for w in want),
              f"{name}: every figure present and the arithmetic adds up (final {total_after - 130})")
    check(figures(ba_acc).replace("Business Administration", "X") == figures("PhD in Accounting").replace("Accounting", "X")
          and figures(law_pair).replace("Public", "X") == figures("PhD in Private Law").replace("Private", "X"),
          "paired programmes' rows are identical apart from the name")

    law = r.programme_fee_lines("How much does the Bachelor in Law cost?")[0]
    check(law[1] == ["Student Handbook §5.1 tuition table: Bachelor’s Degree in Law - fee per credit hour 92.700 BD, 135 credit hours"]
          and not law[2], "Bachelor in Law: Handbook rate only, no yearly total")

    print("Invented-amount detector")
    context = "total per annum 2781 BD; fee per credit hour 92.7 BD; 1946.7 BD"
    for answer, invented in [("2,781 BD a year", []), ("92.700 BD per credit hour", []), ("BD 2 781", []),
                             ("٢٧٨١ دينار", []), ("11,124 BD over four years", ["11124"]),
                             ("12 514.5 دينار بحريني", ["12514.5"])]:
        check(chat._invented_amounts(answer, context) == invented, f"{answer!r} -> {invented}")


_BA_ACC = ["400", "320", "17280", "1750", "23700", "19030", "130", "18900"]
_NOT_BA_ACC = r"\b315\b|17\D?010|18\D?760|18\D?630|21\D?000\b"
_LAW = ["350", "315", "17010", "1750", "21000", "18760", "130", "18630"]
_NOT_LAW = r"\b320\b|\b400\b|17\D?280|19\D?030|23\D?700|21\D?600"


def live(runs=2):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    corpus = " ".join(json.loads(line)["text"] for line in open(r.CHUNKS_PATH, encoding="utf-8") if line.strip())
    corpus_numbers = {chat._normalise_number(n) for n in re.findall(r"\d[\d,  ]*(?:\.\d+)?", corpus)}
    llb = r"LLB|\b147\b|\b160\b|6\D?240|5\D?760"
    # (question, figures that must appear, pattern that must NOT appear)
    cases = [
        ("How much does the Bachelor in Management Information Systems cost?", ["2781"], None),
        ("How much does the Bachelor in Law cost?", ["92.7", "135"], llb),
        ("كم تكلفة دراسة بكالوريوس القانون؟", ["92.7", "135"], llb),
        ("How much does the Bachelor in Accounting cost?", ["92.7", "135"], r"2\D?363|15\s*%"),
        ("How much does the Bachelor of Business Administration cost?", ["92.7", "135"], r"2\D?781"),
        ("How much does the Bachelor in Political Science cost?", ["92.7", "135"], r"2\D?781"),
        ("How much does the LLB (Hons) Law cost?", ["6240", "5760", "4680", "4992", "5304", "4320", "4608", "4896"], None),
        # PhDs: two pairs with different tables - must give their own pair's
        # figures and none of the other pair's distinctive ones (18,900 is in
        # both: the Law pair's credit-hour subtotal = the other pair's final)
        ("How much does the PhD in Business Administration cost?", _BA_ACC, _NOT_BA_ACC),
        ("How much does the PhD in Accounting cost?", _BA_ACC, _NOT_BA_ACC),
        ("كم تكلفة الدكتوراه في المحاسبة؟", _BA_ACC, _NOT_BA_ACC),
        ("How much does the PhD in Public Law cost?", _LAW, _NOT_LAW),
        ("How much does the PhD in Private Law cost?", _LAW, _NOT_LAW),
        ("كم تكلفة الدكتوراه في القانون الخاص؟", _LAW, _NOT_LAW),
    ]
    print(f"Live model checks ({runs} runs each)")
    for question, must, must_not in cases:
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            plain = answer.translate(chat._ARABIC_DIGITS)
            digits = re.sub(r"[\s,  ]", "", plain).replace("92.700", "92.7")
            amounts = {chat._normalise_number(a or b) for a, b in chat._AMOUNT.findall(plain)}
            invented = sorted(amounts - corpus_numbers)
            missing = [m for m in must if m not in digits]
            borrowed = bool(must_not and re.search(must_not, plain))
            ok = not invented and not missing and not borrowed
            check(ok, f"{question[:55]} run {run + 1}"
                  + ("" if ok else f" (invented {invented}, missing {missing}, other programme's figures {borrowed})"))
            if not ok:
                print("        answer was:", answer)
    # PhD comparisons: "cheaper" wasn't a fee word, so this got no fee note and
    # the model worked out a total itself; then it listed both tables without
    # saying which costs less
    for question, ok_fn, label in (
            ("Which is cheaper, the PhD in Accounting or the PhD in Public Law?",
             lambda a: re.search(r"Public Law[^.]{0,40}\b(?:cheaper|less|lower)", a.split("\n")[0]) is not None,
             "PhD comparison: Public Law named as cheaper"),
            ("Is the PhD in Public Law cheaper than the PhD in Private Law?",
             lambda a: re.search(r"\bsame\b|identical|equal", a.split("**")[0], re.I) is not None,
             "PhD comparison: Public / Private Law cost the same")):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            plain = answer.translate(chat._ARABIC_DIGITS)
            invented = sorted({chat._normalise_number(a or b) for a, b in chat._AMOUNT.findall(plain)} - corpus_numbers)
            ok = ok_fn(answer) and not invented
            check(ok, f"{label} - run {run + 1}" + (f" (invented {invented})" if invented else ""))
            if not ok:
                print("        answer was:", answer)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
