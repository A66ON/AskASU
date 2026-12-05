"""Regression check for the Master in Computer Science (English-taught).

    python check_master_computer_science.py          # deterministic checks only (no API calls)
    python check_master_computer_science.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

The study plan (-3-4) and course descriptions (-5-8) were in the original
GP2 corpus; the brochure (-1-2) was added on 2026-12-05. Points this checks:
  - The brochure: contacts / programme boxes rejoined, the 2-column Career
    Paths list in order (10), the 8 entry requirements - items 6-8 (transfer
    students, interview, TOEFL 500) are a headingless chunk, keyword-
    guaranteed for entry questions.
  - MCS625 Data Driven Decision Making (Applied Project option, Year 2
    Semester 1) has NO description anywhere: "not described", by code and by
    title (its title comes only from its plan row, whose OCR junk was fixed).
  - Course count: the brochure says "11 Courses" - the Applied Project
    option; the Thesis option has 10. A note gives both (the model had said
    11 for the thesis option and listed MCS691 - a prerequisite - as a course).
  - Fees: the brochure has NO fee section. The programme's own website Fees
    tab (transcribed 2026-12-05): 144.2 BD per credit hour, 1,297.8 BD per
    semester, 2,595.6 BD per year, 250 BD registration per semester, 20%
    (ASU graduates) / 10% (others) first semester only, summer 144.2 BD x max
    6 + 125 BD. The fee table PDF says "Scholarships: N/A" - the own page wins.
"""
import os
import re
import sys

import retrieve as r

failures = []
CAREERS = ["AI/ML Specialist", "Cybersecurity Manager", "Data Scientist", "Cloud Solutions Architect",
           "Software Development Manager", "Blockchain Specialist", "Systems Architect", "IT Consultant",
           "Research Scientist in CS", "University Lecturer"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(prefix):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(prefix))


def deterministic():
    print("Brochure")
    brochure = _doc("Master-Computer-Science-1-2")
    check("Programme Coordinator: Dr. Ahmed Jedidi" in brochure and "Head of Department: Dr. Oualid Ali" in brochure
          and "Language of Study: English" in brochure, "contacts and programme values rejoined")
    check("Total Credit Hours: 36 Credit Hours" in brochure and "Number of Courses: 11 Courses" in brochure,
          "36 credit hours, '11 Courses' (as printed)")
    check(all(f"{i}. {c}\n" in brochure for i, c in enumerate(CAREERS, 1)), "Career Paths: 10, in order")
    entry = brochure[brochure.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 8 and "TOEFL score of 500" in entry, "8 entry requirements, TOEFL 500")
    check("K th" not in brochure and "›" not in brochure, "no badge-strip fragments or guillemet apostrophes")
    check(not re.search(r"\bBD\b|\bBHD\b|scholarship", brochure, re.I), "no fee section in the brochure (known)")

    print("MCS625 (no description)")
    check("MCS 625" not in r.described_codes(), "MCS625 has no description anywhere")
    check(all(f"MCS 6{n}" in r.described_codes() for n in ("11", "12", "13", "14", "21", "22", "23", "24", "31",
                                                           "32", "42", "43", "91", "92", "98", "99")),
          "every other MCS code is described")
    check(r.codes_named_by_title("What does Data Driven Decision Making cover in the Master in Computer Science?") == {"MCS 625"},
          "named by title -> MCS 625 (from its plan row)")
    check("MCS625 Data Driven Decision Making 3 -" in _doc("Master-Computer-Science-3-4"), "plan row's OCR junk corrected")

    print("Study plan options")
    plan = _doc("Master-Computer-Science-3-4")
    option1 = plan[plan.find("Option 1"):plan.find("Option 2")]
    option2 = plan[plan.find("Option 2"):plan.find("Programme Elective Courses")]
    def courses(text):  # coded rows + elective slots, prerequisites excluded
        return len(re.findall(r"(?mi)^(?:mcs\d{3} (?!\+)|.{0,3}elective course)", text))
    check(courses(option1) == 5 and courses(option2) == 4,
          f"Year 2: Applied Project 5 courses (11 in all), Thesis 4 (10 in all) - got {courses(option1)} / {courses(option2)}")

    print("Retrieval")
    top = r.retrieve("What are the entry requirements for the Master in Computer Science?")
    check(any("TOEFL" in c["text"] and c["source"].startswith("Master-Computer-Science") for c in top),
          "entry question gets the TOEFL / interview chunk")
    top = r.retrieve("What careers can I have after the Master in Computer Science?")
    check(any("Career Paths" in c["text"] and c["source"].startswith("Master-Computer-Science") for c in top),
          "career question gets Career Paths")

    print("Fee sources")
    fee = _doc("All-Programmes-Taught-in-English")
    handbook = _doc("Student-Handbook")
    check("Master in Computer Science: 36 credit hours; fee per credit hour 144.2 BD; total per annum 2595.6 BD" in fee
          and "Scholarships: N/A" in fee, "fee table: 144.2 BD, 2,595.6 BD/year, scholarships N/A")
    check("BHD 250 registration fee for first and second semesters" in handbook
          and "BHD 125 registration fee for the summer semester" in handbook, "Handbook 5.2.2: 250 / 125 BHD registration")
    check("Master Programmes" in fee and "144.2 BD, noting that the maximum hours to register is 6" in fee,
          "fee table notes: summer 144.2 BD, max 6 hours")
    # the programme's own Fees tab (website screenshot, 2026-12-05)
    page = _doc("Master-Computer-Science-Fees")
    check("fees for the first semester: 1,297.8 BD" in page and "total estimated tuition fees per year: 2,595.6 BD" in page
          and "semester registration fees: 250 BD" in page, "own fee page: 1,297.8 per semester, 2,595.6 per year, 250 BD")
    check("FIRST SEMESTER ONLY" in page and "20% for graduates of ASU" in page and "10% for other applicants" in page,
          "own fee page: 20% (ASU graduates) / 10% (others), first semester only")
    lines = dict((l, ls) for l, ls, *_ in r.programme_fee_lines("Are there scholarships for the Master in Computer Science?"))
    check(list(lines) == ["Master in Computer Science"] and any("20%" in x for x in lines["Master in Computer Science"]),
          "a Master CS fee question gets its own page's lines (with the scholarships), not the fee table's 'N/A'")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    norm = lambda s: " ".join(s.lower().replace("&", " and ").split())
    not_described = re.compile(r"not (?:been )?(?:described|provided|included|available|given)|no (?:course )?description|"
                               r"do(?:es)? not (?:provide|include|contain|give|describe|specify)|isn['’]?t (?:described|included)|"
                               r"غير (?:مذكور|متوفر|متاح|موصوف|موضح)|لا (?:يوجد|توجد|تتوفر)", re.I)

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    for q in ("What is MCS625?", "What does Data Driven Decision Making cover in the Master in Computer Science?"):
        ask(q, lambda a: not_described.search(a) and re.search(r"MCS\s?625|Data Driven", a, re.I),
            f"MCS625 not described: {q[:40]}")
    ask("How many courses is the Master in Computer Science?",
        lambda a: re.search(r"\b11\b|eleven", a, re.I) and re.search(r"\b10\b|\bten\b", a, re.I), "course count: 11 and 10")
    ask("How many courses do I take in the thesis option of the Master in Computer Science?",
        # 11 may be mentioned for the Applied Project option ("For comparison,
        # the applied-project option requires eleven courses")
        lambda a: re.search(r"\b10\b|\bten\b", a, re.I)
        and not any(re.search(r"\b11\b|eleven", s, re.I) and not re.search(r"applied", s, re.I)
                    for s in re.split(r"(?<=[.!?])\s+", a)), "thesis option: 10")
    ask("How much does the Master in Computer Science cost, including registration fees?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("2595.6", "250")), "fees: 2,595.6 BD/year + 250 BD registration")
    ask("Are there scholarships for the Master in Computer Science?",
        lambda a: re.search(r"\b20\s?%", a) and re.search(r"\b10\s?%", a) and re.search(r"first semester", a, re.I)
        and not re.search(r"\b(?:10|20)\s*BD\b", a), "scholarships: 20% / 10%, first semester only")
    ask("What are the summer fees for the Master in Computer Science?",
        lambda a: all(x in a for x in ("144.2", "125")) and re.search(r"\b6\b|six", a), "summer: 144.2 BD, max 6 hours, 125 BD")
    ask("What career paths does the Master in Computer Science lead to?",
        # (the model sometimes spells out the brochure's "Research Scientist in CS")
        lambda a: all(norm(c) in norm(a).replace("in computer science", "in cs") for c in CAREERS),
        "careers: the brochure's 10")
    ask("What are the entry requirements for the Master in Computer Science?",
        lambda a: "500" in a and re.search(r"interview", a, re.I), "entry: TOEFL 500 + interview")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
