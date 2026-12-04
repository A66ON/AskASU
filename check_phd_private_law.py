"""Regression check for the PhD in Private Law (taught in Arabic; documents in English).

    python check_phd_private_law.py          # deterministic checks only (no API calls)
    python check_phd_private_law.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Fourth and last PhD: 9 required courses (27 credit hours) + 3 of a 9-course
elective pool (9) + PRL799 Doctoral Dissertation (18) = 54; 19 codes, all
described 1:1. Points this checks:
  - Routing: "private law" -> this PhD, "public law" -> the PhD in Public
    Law, plain "law" -> both law PhDs; never the Bachelor in Law / LLB.
  - PRL701 Research Seminar in Comparative Law is required in BOTH law PhDs.
    Its two descriptions are NOT identical - Private Law's is a shorter
    wording of Public Law's (no contradiction); stored per programme.
  - The plan's swapped ASU Credit / NQF Level columns (10 / 3): transcribed
    as 3 credit hours. The plan prints PRL702 as "702PRL".
  - Plan vs description titles differ for PRL703, PRL712, PRL714, PRL730,
    PRL732 (both recorded; either title maps to the code).
  - TOEFL 450 sits in a headingless brochure chunk (keyword-guaranteed).
  - No PhD fee figures anywhere in the corpus.
"""
import os
import re
import sys

import retrieve as r

failures = []
PRIV = "PhD-in-Private-Law"
PUB = "PhD-in-Public-Law"
REQUIRED = {"PRL701", "PRL714", "PRL720", "PRL713", "PRL723", "PRL730", "PRL702", "PRL722", "PRL703"}
ELECTIVES = {"PRL711", "PRL712", "PRL715", "PRL716", "PRL717", "PRL721", "PRL724", "PRL731", "PRL732"}
CAREERS = ["Judge", "Lawyer", "Specialised International Arbitrator", "Specialised Legal Consultant",
           "Legal Expert for Human Rights & International Organisations", "Assistant University Professor",
           "Legal Advisor in Finance, Banking & Insurance"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _text(prefix, part):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(f"{prefix}-{part}"))


def deterministic():
    print("Study plan")
    plan = _text(PRIV, "Study-Plan")
    check(set(re.findall(r"(?m)^Year \d, Semester \d: ([A-Z]{3}\d{3})", plan)) == REQUIRED | {"PRL799"},
          "schedule: 9 required courses + PRL799")
    check(set(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", plan)) == ELECTIVES, "9-course elective pool")
    check(len(re.findall(r"(?m)^Year 2, Semester \d: elective slot", plan)) == 3, "3 elective slots (9 credit hours)")
    rows = re.findall(r"(?m)^(?:Year \d, Semester \d: [A-Z]{3}\d{3}|Elective: [A-Z]{3}\d{3}) .*", plan)
    check(rows and all("- 3 credit hours" in row for row in rows if "PRL799" not in row),
          "every course row says 3 credit hours (not the printed 10)")
    check("prerequisite PRL702" in plan, "PRL703's prerequisite PRL702 (printed '702PRL')")

    print("Descriptions")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check((REQUIRED | ELECTIVES | {"PRL799"}) <= described, "all 19 codes described")
    desc = _text(PRIV, "Course-Descriptions")
    check(len(set(re.findall(r"(?m)^PRL \d{3}", desc))) == 19, "19 description headings (1:1 with the plan)")
    blocks = [re.search(r"PRL 701.*?Prerequisite: None", _text(p, "Course-Descriptions"), re.S) for p in (PRIV, PUB)]
    check(all(blocks) and blocks[0].group(0) != blocks[1].group(0),
          "PRL701: described in both law PhDs, in different wording (known)")
    for title, code in (("Advanced Studies in Implementation Law", "PRL 732"), ("Advanced Studies in Execution Law", "PRL 732"),
                        ("Advanced Studies in Provisions of Obligation", "PRL 712"),
                        ("Advanced Studies in Rules of Obligation", "PRL 712"),
                        ("Advanced Studies in Civil and Commercial Procedural Law", "PRL 730")):
        check(code in r.codes_named_by_title(f"What is {title}?"), f"title '{title}' -> {code}")

    print("Brochure")
    brochure = _text(PRIV, "Brochure")
    check("Language of Study: Arabic" in brochure and "Programme Coordinator: Dr. Nasiem Shawawreh" in brochure
          and "Head of Department: Dr. Husein Bani Issa" in brochure, "contacts and programme values rejoined")
    check("Total Credit Hours: 54 Credit Hours" in brochure and "Study Period: 3 Years" in brochure, "3 years, 54 credit hours")
    check(all(f"{i}. {c}\n" in brochure for i, c in enumerate(CAREERS, 1)), "Career Paths list as the page shows it")
    check("›" not in brochure and "K th in e" not in brochure, "no guillemet apostrophes or badge-strip fragments")

    print("Routing")
    detect = lambda q: set(r._detect_program_prefix(q)[0])
    check(detect("PhD in Private Law entry requirements") == {PRIV}, "PhD + private law -> PhD in Private Law")
    check(detect("PhD in Public Law entry requirements") == {PUB}, "PhD + public law -> PhD in Public Law (not Private)")
    check(detect("Is there a PhD in law?") == {PUB, PRIV}, "PhD + plain 'law' -> both law PhDs")
    check(detect("Compare the PhD in Public Law and the PhD in Private Law") == {PUB, PRIV}, "comparison -> both")
    check(detect("What is Private International Law in the PhD in Private Law?") == {PRIV},
          "'Private International Law' course title doesn't confuse routing")
    check(len(detect("What PhD programmes does ASU offer?")) == 4, "bare PhD -> all four PhDs")
    check(detect("Bachelor in Law entry requirements") == {"Bachelor-in-Law-AR"}, "the Bachelor in Law still routes to itself")
    for q, part in (("Which elective courses can I choose in the PhD in Private Law?", "Study-Plan"),
                    ("What are the entry requirements for the PhD in Private Law?", "Brochure"),
                    ("What careers can I have after a PhD in Private Law?", "Brochure")):
        top = r.retrieve(q)[:6]
        check(top[0]["source"].startswith(PRIV) and any(c["source"].startswith(f"{PRIV}-{part}") for c in top),
              f"{q[:45]}... -> Private Law {part} first")
    top = r.retrieve("What are the entry requirements for the PhD in Private Law?")
    check(any(c["source"].startswith(PRIV) and "not less than 450" in c["text"] for c in top),
          "entry requirements: the TOEFL 450 chunk is in the context")
    for q, own in (("What is PRL701 in the PhD in Private Law?", PRIV), ("What is PRL701 in the PhD in Public Law?", PUB)):
        check(r.retrieve(q)[0]["source"].startswith(own), f"PRL701 + {own}: that programme's description first")
    check(not r.dual_award_fee_rows("How much does the PhD in Private Law cost?")
          and not r.programme_fee_lines("How much does the PhD in Private Law cost?"),
          "PhD in Private Law fees: no LLB / Bachelor in Law fee rows attached")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    norm = lambda s: " ".join(s.lower().replace("&", " and ").split())
    print(f"Live model checks ({runs} runs each)")

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = ok_fn(answer)
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("How many credit hours is PRL720 in the PhD in Private Law?",
        lambda a: re.search(r"\b3\b|three|٣", a) is not None and not re.search(r"\b10 credit", a), "PRL720: 3 credit hours")
    ask("Which elective courses can I choose in the PhD in Private Law?",
        lambda a: sum(c in a.replace(" ", "") for c in ELECTIVES) >= 8, "elective pool listed (8+ of 9 codes)")
    ask("What career paths does the PhD in Private Law lead to?",
        lambda a: all(norm(c.split(" for ")[0]) in norm(a) for c in CAREERS), "careers: the brochure's list")
    for question in ("What are the entry requirements for the PhD in Private Law?",
                     "ما هي شروط القبول في برنامج الدكتوراه في القانون الخاص؟"):
        ask(question, lambda a: "450" in a.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")),
            f"entry requirements ({'Arabic' if question[0] > 'z' else 'English'}): TOEFL 450")
    ask("How much does the PhD in Private Law cost?",
        # full fee coverage (every figure, no other PhD's) is in check_fees.py
        lambda a: not re.search(r"[؀-ۿ]", a) and "18630" in re.sub(r"[\s,  ]", "", a)
        and not re.search(r"\b(?:92\.7|160|6,?240|5,?760)\b", a),
        "fees: in English, final cost 18,630 BHD, no LLB / Bachelor figures")
    ask("What is the course Advanced Studies in Execution Law in the PhD in Private Law?",
        lambda a: "PRL" in a.replace(" ", "").upper() and re.search(r"execution|enforcement", a, re.I) is not None,
        "course by description title -> PRL732")
    ask("What is PRL701 in the PhD in Private Law?",
        # a bare one-liner ("PRL 701 is the Research Seminar in Comparative
        # Law.") is right too - same allowance as check_phd_public_law.py
        lambda a: "comparative" in a.lower() and "insurance" not in a.lower(), "PRL701 in Private Law")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
