"""Regression check for the Master in Human Resources Management (taught in Arabic; documents in English).

    python check_master_human_resources.py          # deterministic checks only (no API calls)
    python check_master_human_resources.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -1-2 (brochure; page 1 transcribed - sidebar and a 5-rate
statistics panel interleaved, CIPD affiliation only as a logo), -3 (study
plan, one image-only page, transcribed), -4-7 (course descriptions, text
layer), plus its website Fees tab (no scholarship section).

KNOWN, NOT CHECKED (Omar's decision - ingested as given, not reconciled): the
study plan and the course descriptions use mostly different codes (plan
BA602 / BA603 / HR632 / HR645 / HR692 / HR698 / HR646 / HR647 / BA663 / BA653;
descriptions BA601 / HR631 / HR633 / HR638 / HR639 / HR644 / HR699 / BA661 /
HR640 / HR641 / HR642). Only the parts that aren't ambiguous are checked here.
"""
import os
import re
import sys

import retrieve as r

failures = []
HRM = "Master-in-Human-Resources-Management"
DESC_CODES = ["BA601", "HR631", "HR633", "HR635", "HR637", "HR638", "HR639", "HR644", "HR699", "BA654", "BA661",
              "HR640", "HR641", "HR642", "HR643", "HR691"]
CAREERS = ["Human Resources Manager", "Organisational Development Consultant", "Workforce Planning Manager",
           "Labour Policy Consultant", "Training & Development Manager", "Compensation & Benefits Manager",
           "Recruitment Manager", "Performance & Competencies Manager", "University Lecturer"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(name):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == name)


def deterministic():
    print("Study plan and course descriptions (ingested as given)")
    plan, desc = _doc(f"{HRM}-3.pdf"), _doc(f"{HRM}-4-7.pdf")
    rows = re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: ([A-Z]{2}\d{3})", plan)
    check(rows == ["BA602", "BA603", "HR632", "HR637", "HR645", "HR691", "HR692", "HR698", "HR697"],
          "plan schedule transcribed in order")
    check(re.findall(r"(?m)^Elective: ([A-Z]{2}\d{3})", plan)
          == ["BA654", "BA663", "BA653", "HR635", "HR643", "HR646", "HR647"], "plan: 7 electives")
    check("HR697 Applied Project - 6 credit hours, prerequisite 24 Credit Hours" in plan, "HR697 row: 6 h, prereq 24 h")
    check(len(re.findall(r"(?m)^(?:BA|HR)\d{3} - ", desc)) == 16, "16 description headings (HR638's en dash fixed)")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in DESC_CODES), "all 16 description codes described")
    check("HR697" not in described and "HR 697" not in desc and "HR697" not in desc, "HR697 Applied Project: no description")
    glossary = r.build_code_glossary()
    check(glossary.get("HR 697") == "Applied Project" and glossary.get("HR 645")
          == "Compensation and Performance Management in HRM", "plan-only codes have their plan titles")
    check(glossary.get("HR 638") == "Motivations & Compensations Management", "description titles kept")

    print("Brochure, routing, fees")
    br = _doc(f"{HRM}-1-2.pdf")
    check("Programme Coordinator: Dr. Adel AlZyoud" in br and "Graduate Satisfaction Rate 91.00%" in br,
          "page 1 transcribed")
    check("CIPD - Chartered Institute of Personnel and Development" in br, "CIPD affiliation captured (logo)")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 9, in order")
    entry = br[br.find("Entry Requirements"):]
    check(all(f"\n{i}. " in entry for i in range(1, 10)) and "not less than 450" in entry and "'Good'" in entry,
          "Entry Requirements: 9, TOEFL 450, guillemets fixed")
    det = lambda q: (r._detect_program_prefix(q) or [None])[0]
    check(det("What is the Master in Human Resources Management?") == (HRM,), "routes to itself")
    check(det("What is the Human Resources track?") == ("Human-Resources-Track",), "the Bachelor's HR track unchanged")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Human Resources Management cost?"))
    text = " ".join(lines.get("Master in Human Resources Management", []))
    check(list(lines) == ["Master in Human Resources Management"] and all(x in text for x in (
        "per credit hour: 144.2 BD", "per year: 2,595.6 BD", "registration fees: 250 BD", "NO scholarships",
        "summer term (optional): 144.2 BD")) and "20%" not in text.replace("20% / 10%)", ""),
        "own fee lines: 144.2 / 2,595.6 / 250 BD, no scholarships, summer terms")
    check([l for l, *_ in r.programme_fee_lines("How much does the Human Resources track cost?")]
          == ["Human Resources Track"], "HR track fee lines unchanged")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(" ".join(answer.split())))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("What is HR697?",
        lambda a: re.search(r"not (?:been )?(?:described|included|provided|detailed)|no (?:detailed )?(?:course )?description|"
                            r"do(?:es)? not (?:provide|include|contain|give) (?:a |any )?(?:detailed )?(?:course )?description", a, re.I),
        "HR697 Applied Project: not described")
    ask("How much does the Master in Human Resources Management cost?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("144.2", "2595.6", "250"))
        and not re.search(r"\b(?:20|10|30|15)\s?%", a) and not re.search(r"92\.7|2[,\s]?781", a),
        "fees: 144.2 / 2,595.6 / 250 BD, no scholarship tiers, not the HR track's")
    ask("What are the career paths after the Master in Human Resources Management?",
        lambda a: sum(c.split()[0].lower() in a.lower() for c in CAREERS) >= 8, "careers: the brochure's 9")
    ask("What is the TOEFL requirement for the Master in Human Resources Management?",
        lambda a: re.search(r"\b450\b|٤٥٠", a), "TOEFL 450")
    ask("Does the Master in Human Resources Management have a professional affiliation?",
        lambda a: re.search(r"CIPD|Chartered Institute of Personnel", a), "CIPD")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
