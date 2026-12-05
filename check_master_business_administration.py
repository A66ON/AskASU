"""Regression check for the Master in Business Administration (MBA; taught in Arabic, documents in English).

    python check_master_business_administration.py          # deterministic checks only (no API calls)
    python check_master_business_administration.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -Brochure (page 1 transcribed - 205 "(cid:N)" tokens,
scrambled OCR), -Study-Plan (one image-only page of 240 images, transcribed),
-Course-Descriptions (OCR'd; "ECQ601" corrected). Points this checks:
  - 18 codes, all described: 7 compulsory, BA698 Thesis, BA697 Applied
    Project, a 9-course elective pool (Thesis track takes 2, Applied Project
    track 3).
  - BA603: plan "Data Analytics and Decision Making" (canonical) vs
    description "Data Driven Decision Making" - both map to BA603. The same
    description title is ALSO MCS625 in the Master in CS: a question naming
    a programme gets that programme's course; a bare title gets both.
  - BA698 Thesis: the plan's ASU Credit column prints 3, but 36 credit hours
    (27 + 9) and its NQF credit 36 give 9 - recorded as 9.
  - Routing / fees: "Master in Business Administration" says "business
    administration" - it must not get the Bachelor's routing or 92.7 BD fee
    line. Fees: its own website Fees tab (transcribed 2026-12-05, = the
    Master in Law's): 144.2 BD per credit hour, 1,297.8 BD per semester,
    2,595.6 BD per year, 250 BD registration, summer max 6 + 125 BD, NO
    scholarships.
"""
import os
import re
import sys

import retrieve as r

failures = []
MBA = "Master-in-Business-Administration"
COMPULSORY = ["BA602", "BA603", "BA631", "BA641", "BA611", "ACF611", "BA664"]
ELECTIVES = ["BA645", "BA621", "ECO601", "BA654", "BA653", "BA662", "BA663", "BA691", "MIS611"]
CAREERS = ["Chief Executive Officer", "Strategy Manager", "Business Consultant", "Major Projects Manager",
           "Business Development Manager", "International Marketing Manager",
           "Innovation & Entrepreneurship Manager", "University Lecturer"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(part):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == f"{MBA}-{part}.pdf")


def deterministic():
    print("Study plan and descriptions")
    plan, desc = _doc("Study-Plan"), _doc("Course-Descriptions")
    check(re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: ([A-Z]{2,3}\d{3})", plan)
          == COMPULSORY[:5] + ["ACF611", "BA664", "BA698", "BA697"], "schedule: 7 compulsory + BA698 + BA697, in order")
    check(re.findall(r"(?m)^Elective: ([A-Z]{2,3}\d{3})", plan) == ELECTIVES, "9-course elective pool")
    check(len(re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: programme elective slot", plan)) == 3,
          "3 elective slots (2 on the Thesis track, 3 on the Applied Project track)")
    check("BA698 Thesis - 9 credit hours" in plan and "ASU Credit column prints 3" in plan,
          "BA698 recorded as 9 credit hours (plan prints 3 - noted)")
    check("BA697 Applied Project - 6 credit hours, prerequisite 24 Credit Hours" in plan, "BA697: 6 credit hours, 24 h prerequisite")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in COMPULSORY + ELECTIVES + ["BA697", "BA698"]), "all 18 codes described")
    check("ECO601 - Managerial Economics" in desc and "ECQ" not in desc, "ECQ601 OCR slip corrected")

    print("Titles")
    g = r.build_code_glossary()
    check(g.get("BA 603") == "Data Analytics and Decision Making" and g.get("BA 631") == "Human Resources Management",
          "plan titles canonical (BA603, BA631)")
    check(r.codes_named_by_title("What is Data Analytics and Decision Making?") == {"BA 603"}, "plan title -> BA603")
    check(r.codes_named_by_title("What is Data Driven Decision Making in the Master in Business Administration?") == {"BA 603"},
          "description title + MBA -> BA603 only")
    check(r.codes_named_by_title("What is Data Driven Decision Making in the Master in Computer Science?") == {"MCS 625"},
          "same title + Master in CS -> MCS625 only")
    check(r.codes_named_by_title("What is Data Driven Decision Making?") == {"BA 603", "MCS 625"}, "bare title -> both")

    print("Brochure")
    br = _doc("Brochure")
    check("Programme Coordinator: Dr. Sakher Al-Najdawi" in br and "Language of Study: Arabic" in br
          and "Total Credit Hours: 36 Credit Hours" in br, "programme boxes and contacts")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 8, in order")
    entry = br[br.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 9 and "not less than 450" in entry, "9 entry requirements, TOEFL 450")
    check("›" not in br and "‹" not in br and not re.search(r"\bBD\b|scholarship", br, re.I),
          "no guillemets; no fee section (known)")

    print("Routing and fees")
    check(r._detect_program_prefix("What are the electives in the Master in Business Administration?")[0] == (MBA,),
          "Master in Business Administration -> the MBA (not the Bachelor)")
    check(r._detect_program_prefix("How much does the Bachelor of Business Administration cost?")[0]
          == ("Bachelor-of-Business-Administration",), "the Bachelor still routes to itself")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Business Administration cost?"))
    text = " ".join(lines.get("Master in Business Administration", []))
    # its own Fees tab (website screenshot, 2026-12-05) - same as the Master
    # in Law's
    check(list(lines) == ["Master in Business Administration"] and all(x in text for x in (
        "fees per credit hour: 144.2 BD", "first semester: 1,297.8 BD", "per year: 2,595.6 BD",
        "registration fees: 250 BD", "lists NO scholarships", "maximum 6 credit hours", "125 BD")),
        "MBA fee lines from its own page: 144.2 / 1,297.8 / 2,595.6 BD, 250 BD, no scholarships, summer (no Bachelor line)")
    check([l for l, *_ in r.programme_fee_lines("How much does the Bachelor of Business Administration cost?")]
          == ["Bachelor of Business Administration"], "Bachelor fee lines unchanged")
    top = r.retrieve("Which electives can I choose in the Master in Business Administration?")
    check(any("Elective: BA645" in c["text"] for c in top), "elective question gets the elective pool")
    top = r.retrieve("What are the entry requirements for the Master in Business Administration?")
    check(any("TOEFL" in c["text"] and c["source"].startswith(MBA) for c in top), "entry question gets the TOEFL chunk")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    norm = lambda s: " ".join(s.lower().replace("&", " and ").split())
    digits = lambda s: re.sub(r"[\s, ]", "", s)

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("Which electives can I choose in the MBA?",
        lambda a: sum(c in re.sub(r"\s", "", a) for c in ELECTIVES) >= 8, "electives: the 9-course pool (MBA)")
    ask("How many credit hours is the thesis in the Master in Business Administration?",
        lambda a: re.search(r"\b9\b|nine", a, re.I) and not re.search(r"\b3 credit", a, re.I), "BA698 Thesis: 9 credit hours")
    ask("How much does the Master in Business Administration cost?",
        lambda a: all(x in digits(a) for x in ("144.2", "2595.6", "250")) and not re.search(r"92\.7|\b135\b|\b(?:20|10)\s?%", a),
        "fees: 144.2 BD, 2,595.6 BD/year, 250 BD - nothing from the Bachelor / Master CS")
    ask("What is Data Driven Decision Making?",
        lambda a: re.search(r"BA\s?603", a) and re.search(r"MCS\s?625", a), "shared title: both BA603 and MCS625")
    ask("What career paths does the Master in Business Administration lead to?",
        lambda a: all(norm(c) in norm(a) for c in CAREERS), "careers: the brochure's 8")
    ask("What are the entry requirements for the Master in Business Administration?",
        lambda a: "450" in a and re.search(r"recommendation", a, re.I), "entry: TOEFL 450 + recommendation letters")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
