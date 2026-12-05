"""Regression check for the Master in Political Science (taught in Arabic; documents in English).

    python check_master_political_science.py          # deterministic checks only (no API calls)
    python check_master_political_science.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -1-2 (brochure, "Master of Political Science"; page 1
transcribed - sidebar and a 2-rate statistics panel interleaved), -3 (study
plan, one image-only page, transcribed; ASU's ENG_Plan-Master-in-Political-
Science.pdf export has the same content with a text layer and was used to
check it - not ingested), -4-7 (course descriptions, OCR'd), plus its website
Fees tab.

All 16 codes are described (POL699 Thesis and POL698 Applied Project too).
POL611 and POL641-646 are shared with the Master in International Relations
(same code, title and description - the College of Administrative Sciences'
common backbone, stored per programme, NOT an error); POL643 (compulsory here,
elective there) and POL642 (Year 1 S2 here, Year 2 S1 there) differ in status
/ semester - a note gives both.
Known gaps (reported, not fixed): the brochure lists 9 Career Paths; the live
website shows a 10th ("Electoral Campaign Manager") that is in no ingested
document. The brochure says "9 Courses + Thesis or 10 Courses + Applied
Project", but the plan has one row (POL699 Thesis OR POL698 Applied Project,
6 credit hours each) after the same 10 courses.
"""
import os
import re
import sys

import retrieve as r

failures = []
MPS = "Master-of-Political-Science"
CODES = ["POL611", "POL612", "POL641", "POL613", "POL621", "POL642", "POL631", "POL643", "POL699", "POL698",
         "POL644", "POL614", "POL622", "POL632", "POL645", "POL646"]
SHARED_WITH_IR = ["POL611", "POL641", "POL642", "POL643", "POL644", "POL645", "POL646"]
ELECTIVES = ["POL644", "POL614", "POL622", "POL632", "POL645", "POL646"]
ELECTIVE_TITLES = ["Contemporary International Politics", "Parliamentary Studies", "Area Studies",
                   "Modern and Contemporary Trends in Political Thought", "International Organization and Agencies",
                   "International Political Crisis Management"]
CAREERS = ["Political Consultant", "Public Policy Analyst", "Strategic Researcher", "Parliamentary Consultant",
           "International Relations Consultant", "Security & Political Analyst", "University Lecturer", "Diplomat",
           "News Analyst"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(name):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == name)


def deterministic():
    print("Study plan and course descriptions")
    plan, desc = _doc(f"{MPS}-3.pdf"), _doc(f"{MPS}-4-7.pdf")
    rows = re.findall(r"(?m)^Year \d, Semester \d: ([A-Z]{3}\d{3})", plan)
    check(rows == ["POL611", "POL612", "POL641", "POL613", "POL621", "POL642", "POL631", "POL643", "POL699"],
          "plan schedule in order (8 compulsory + Thesis / Applied Project row)")
    check("POL699 Thesis OR POL698 Applied Project - 6 credit hours, prerequisite 24 Credit Hours" in plan,
          "Thesis or Applied Project: one row, 6 credit hours, prerequisite 24 h")
    check(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", plan) == ELECTIVES, "plan: 6 electives in order")
    check(plan.count("programme elective slot") == 2, "2 elective slots")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in CODES), "all 16 codes described (incl. POL699 / POL698)")
    check(len(re.findall(r"(?m)^POL \d{3}\s*-", desc)) == 16, "16 description headings")
    glossary = r.build_code_glossary()
    check(glossary.get("POL 614") == "Parliamentary Studies" and glossary.get("POL 698") == "Applied Project",
          "titles in the glossary")
    check("challenges posed by modernity" in desc and "modemnity" not in desc, "OCR slip corrected")
    check(all({"Master in Political Science", "Master in International Relations"}
              <= r.programmes_printing_code(c[:3] + " " + c[3:]) for c in SHARED_WITH_IR),
          "POL611 / POL641-646 kept in both Masters (shared backbone)")
    check(r.programmes_printing_code("POL 612") == {"Master in Political Science"}, "POL612 is this programme's only")
    check(set(r.POLITICAL_MASTERS_SHARED_STATUS) == {"POL 643", "POL 642"}, "status note: POL643 and POL642")

    print("Brochure, routing, fees")
    br = _doc(f"{MPS}-1-2.pdf")
    check("Programme Coordinator: Dr. Rashed Al-Rasheed" in br and "Advisory Board Satisfaction Rate 87.60%" in br,
          "page 1 transcribed")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)) and "10. " not in br.split("Career Paths")[1][:400],
          "Career Paths: the brochure's 9, in order (no 10th)")
    check("Electoral Campaign Manager" not in "\n".join(d["text"] for d in r._document_texts()),
          "the website's 10th career is in no document (known gap)")
    check("not less than 450" in br and "'Good'" in br, "TOEFL 450; guillemets fixed")
    det = lambda q: (r._detect_program_prefix(q) or [None])[0]
    check(det("What is the Master in Political Science?") == (MPS,), "routes to itself")
    check(det("What is the Master of Political Science?") == (MPS,), "brochure's name routes too")
    check(det("What is the Master in International Relations?") == ("Master-in-International-Relations",), "IR unchanged")
    srcs = [c["source"] for c in r.retrieve("What is POL641 in the Master in International Relations?")]
    check(srcs[0].startswith("Master-in-International-Relations"), "a shared code asked for IR leads with IR's chunk")
    srcs = [c["source"] for c in r.retrieve("What is POL641 in the Master in Political Science?")]
    check(srcs[0].startswith(MPS), "... and asked for this programme, with its own")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Political Science cost?"))
    text = " ".join(lines.get("Master in Political Science", []))
    check(list(lines) == ["Master in Political Science"] and all(x in text for x in (
        "per credit hour: 144.2 BD", "per year: 2,595.6 BD", "registration fees: 250 BD", "20% for graduates of ASU",
        "10% for other applicants", "ASU fee table note (all Master programmes): Summer term")),
        "own fee lines (144.2 / 2,595.6, 20% / 10%) + the Master-wide summer note; not the Bachelor's")
    check([l for l, *_ in r.programme_fee_lines("How much does the Bachelor in Political Science cost?")]
          == ["Bachelor in Political Science"], "Bachelor in Political Science fee lines unchanged")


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
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("Which electives can I choose in the Master in Political Science?",
        lambda a: sum(t.lower() in " ".join(a.split()).lower() for t in ELECTIVE_TITLES) >= 6, "electives: all 6 titles")
    ask("What are the career paths after the Master in Political Science?",
        lambda a: sum(c.split()[0].lower() in a.lower() for c in CAREERS) >= 8 and "Electoral" not in a,
        "careers: the brochure's 9, nothing invented")
    ask("Is POL643 compulsory in the Master in Political Science?",
        lambda a: re.search(r"\bcompulsory\b|\brequired\b|\bcore\b", a, re.I) and not re.search(r"\bnot\s+compulsory", a, re.I),
        "POL643: compulsory here")
    # (1 of 3 answered just "POL 699 is the Thesis course." - correct, terse)
    ask("What is POL699?", lambda a: re.search(r"thesis", a, re.I)
        and not re.search(r"not (?:been )?(?:described|provided)|no description", a, re.I),
        "POL699 Thesis: described")
    ask("What is the prerequisite for the Thesis in the Master in Political Science?",
        lambda a: re.search(r"\b24\b|٢٤", a), "Thesis prerequisite: 24 credit hours")
    ask("How much does the Master in Political Science cost?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("144.2", "2595.6", "250"))
        and re.search(r"\b20\s?%", a) and re.search(r"\b10\s?%", a) and not re.search(r"92\.7", a),
        "fees: 144.2 / 2,595.6 / 250 BD, 20% / 10%, not the Bachelor's")
    ask("ما هي رسوم ماجستير العلوم السياسية؟",
        lambda a: "2" in a and re.search(r"2[,.\s٬]?595[.,٫]6|٢[,.٬]?٥٩٥[.,٫]٦", a) and not re.search(r"92\.7", a),
        "fees in Arabic: 2,595.6 BD")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
