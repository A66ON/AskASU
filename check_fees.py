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
    law = r.programme_fee_lines("How much does the Bachelor in Law cost?")[0]
    check(law[1] == ["Student Handbook §5.1 tuition table: Bachelor’s Degree in Law - fee per credit hour 92.700 BD, 135 credit hours"]
          and not law[2], "Bachelor in Law: Handbook rate only, no yearly total")

    print("Invented-amount detector")
    context = "total per annum 2781 BD; fee per credit hour 92.7 BD; 1946.7 BD"
    for answer, invented in [("2,781 BD a year", []), ("92.700 BD per credit hour", []), ("BD 2 781", []),
                             ("٢٧٨١ دينار", []), ("11,124 BD over four years", ["11124"]),
                             ("12 514.5 دينار بحريني", ["12514.5"])]:
        check(chat._invented_amounts(answer, context) == invented, f"{answer!r} -> {invented}")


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


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
