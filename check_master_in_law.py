"""Regression check for the Master in Law (taught in Arabic; documents in English).

    python check_master_in_law.py          # deterministic checks only (no API calls)
    python check_master_in_law.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: Master-in-Law-Brochure.pdf, -4-8.pdf and
-Course-Descriptions.pdf. The last two are the SAME Course Description
content (ASU's "Study Plan" and "Course Description" links both serve it) -
there is no year-by-year study plan anywhere. Both are ingested as given;
retrieval de-duplicates identical text within a programme so the pair
doesn't take two context slots per chunk. Points this checks:
  - 20 codes, all described: compulsory ML601/611/651; path compulsory -
    Private MCL620/ML614/ML681, Public ML661/ML631/ML641; path electives
    (9 credit hours = 3 of the 5 - INFERRED, the documents don't state it) -
    Private ML612/613/615, MCL622/629, Public ML632/633/634/642/671; ML600
    Thesis (9 credit hours).
  - "10 Courses + Applied Project" is only named - no code, credit hours or
    description: "not described".
  - Fees: the brochure has none; its own website Fees tab (transcribed
    2026-12-05): 144.2 BD per credit hour, 1,297.8 BD per semester, 2,595.6 BD
    per year, 250 BD registration, summer 144.2 BD x max 6 + 125 BD, and NO
    scholarships - the Master in CS's 20% / 10% must not be borrowed.
  - Routing: "Master in Law" is its own programme; its Public Law path is not
    the PhD in Public Law.
"""
import os
import re
import sys

import retrieve as r

failures = []
ML = "Master-in-Law"
GROUPS = {
    "compulsory": ["ML601", "ML611", "ML651"],
    "private path compulsory": ["MCL620", "ML614", "ML681"],
    "public path compulsory": ["ML661", "ML631", "ML641"],
    "private path electives": ["ML612", "ML613", "ML615", "MCL622", "MCL629"],
    "public path electives": ["ML632", "ML633", "ML634", "ML642", "ML671"],
    "thesis": ["ML600"],
}
CAREERS = ["Legal Researcher", "Judge", "International Arbitrator", "Specialist Lawyer", "Legal Consultant",
           "Specialist Legal Counsel", "University Lecturer", "Legal Affairs Manager"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(source):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == source)


def deterministic():
    print("Course descriptions")
    a, b = _doc(f"{ML}-4-8.pdf"), _doc(f"{ML}-Course-Descriptions.pdf")
    check(a and a == b, "-4-8 and -Course-Descriptions are the same content (known - no study plan exists)")
    codes = re.findall(r"(?m)^((?:ML|MCL)\d{3}) ", a)
    check(sorted(set(codes)) == sorted(c for g in GROUPS.values() for c in g), f"20 codes ({len(set(codes))})")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for g in GROUPS.values() for c in g), "all 20 described")
    sections = {
        "compulsory": a[a.find("Programme Compulsory Courses"):a.find("Compulsory Requirements depending on the path")],
        "private path compulsory": a[a.find("Private Law Path:"):a.find("Public Law Path:")],
        "public path compulsory": a[a.find("Public Law Path:"):a.find("Programme Elective Courses")],
        "private path electives": a[a.find("Elective Courses: (Private Law Path)"):a.find("Elective Courses: (Public Law Path)")],
        "public path electives": a[a.find("Elective Courses: (Public Law Path)"):a.find("The Thesis is a compulsory")],
        "thesis": a[a.find("The Thesis is a compulsory"):],
    }
    for name, section in sections.items():
        check(re.findall(r"(?m)^((?:ML|MCL)\d{3}) ", section) == GROUPS[name], f"{name}: {', '.join(GROUPS[name])}")
    check("Programme Elective Courses depending on the path: (9 Credit Hours)" in a,
          "electives: 9 credit hours per path (5 listed -> 3 taken, inferred)")
    check("ML600 Thesis( 9 Credit Hours)" in a and "pass (21) credit" in a, "ML600 Thesis: 9 credit hours, needs 21 + ML601")
    check(not re.search(r"(?i)applied project", a), "no Applied Project course in the descriptions (known gap)")

    print("Brochure")
    br = _doc(f"{ML}-Brochure.pdf")
    check("Programme Coordinator: Dr. Mohamed Abdel Salam" in br and "Language of Study: Arabic" in br
          and "9 Courses + Thesis, or 10 Courses + Applied Project" in br, "programme boxes and contacts rejoined")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 8, in order")
    entry = br[br.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 4 and "not less than 450" in entry, "4 entry requirements, TOEFL 450")
    check("General Statistics: Employer Satisfaction Rate 90.00%" in br and "Rate\ncapable" not in br,
          "statistics panel separated from the Aims")
    check("K th" not in br and "›" not in br and not re.search(r"\bBD\b|scholarship", br, re.I),
          "no badge fragments / guillemets; no fee section (known)")

    print("Routing and retrieval")
    check(r._detect_program_prefix("Which courses are in the Public Law path of the Master in Law?")[0] == (ML,),
          "Master in Law -> its own files (not the PhD in Public Law)")
    check(r._detect_program_prefix("What is the PhD in Public Law?")[0] == ("PhD-in-Public-Law",), "PhD in Public Law unchanged")
    check(r._detect_program_prefix("Bachelor in Law entry requirements")[0] == ("Bachelor-in-Law-AR",), "Bachelor in Law unchanged")
    top = r.retrieve("Which courses are in the Public Law path of the Master in Law?")
    keys = [(r._program_label(c["source"]), c["text"]) for c in top]
    check(len(keys) == len(set(keys)) and len(top) >= 5, f"no duplicate chunks from the identical files ({len(top)} distinct)")
    check(top[0]["source"].startswith(ML), "Master in Law files first")
    top = r.retrieve("What career paths does the Master in Law lead to?")
    check(any("Career Paths" in c["text"] and c["source"].startswith(ML) for c in top), "career question gets Career Paths")

    print("Fees")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Law cost?"))
    text = " ".join(lines.get("Master in Law", []))
    # its own Fees tab (website screenshot, 2026-12-05) replaces the
    # Handbook-based fallback lines
    check(list(lines) == ["Master in Law"] and all(x in text for x in (
        "fees per credit hour: 144.2 BD", "first semester: 1,297.8 BD", "second semester: 1,297.8 BD",
        "per year: 2,595.6 BD", "registration fees: 250 BD", "maximum 6 credit hours", "125 BD")),
        "fee lines from its own page: 144.2 / 1,297.8 x 2 / 2,595.6 BD, 250 BD, summer max 6 + 125 BD")
    check("lists NO scholarships" in text and "%" not in text.split("unlike")[0],
          "own page: no scholarships (the Master in CS's 20% / 10% only named as NOT this programme's)")
    check(round(144.2 * 9, 2) == 1297.8 and round(1297.8 * 2, 2) == 2595.6, "arithmetic: 144.2 x 9 = 1,297.8, x 2 = 2,595.6")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    norm = lambda s: " ".join(s.lower().split())
    digits = lambda s: re.sub(r"[\s, ]", "", s)

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("Which electives do I take in the Public Law path of the Master in Law?",
        lambda a: all(c in a.replace(" ", "") for c in GROUPS["public path electives"])
        and re.search(r"\b(?:three|3)\b", a, re.I) and not re.search(r"\ball (?:five|5)\b", a, re.I),
        "Public Law electives: the 5 listed, 3 taken")
    ask("Which courses are compulsory in the Private Law path of the Master in Law?",
        lambda a: all(c in a.replace(" ", "") for c in GROUPS["private path compulsory"]) and not re.search(r"PPL|PRL", a),
        "Private Law path compulsory courses (no PhD codes)")
    ask("What is the Applied Project in the Master in Law?",
        lambda a: re.search(r"not (?:been )?(?:described|provided|included|available|given|detailed)|no (?:description|details)|"
                            r"do(?:es)? not (?:provide|include|give|describe|specify)|no course code", a, re.I),
        "Applied Project: not described")
    ask("How much does the Master in Law cost?",
        lambda a: all(x in digits(a) for x in ("2595.6", "250")) and not re.search(r"\b(?:20|10)\s?%", a),
        "fees: 2,595.6 BD/year + 250 BD registration, no scholarship borrowed")
    ask("Are there scholarships for the Master in Law?",
        lambda a: not re.search(r"\b(?:20|10)\s?%", a), "scholarships: none invented")
    ask("In which semester do I take ML631 in the Master in Law?",
        lambda a: not re.search(r"\b(?:first|second|1st|2nd)\s+(?:semester|year)\b(?![^.]*not)", a, re.I)
        or re.search(r"not|no (?:year|semester)", a, re.I), "no invented semester placement")
    ask("What career paths does the Master in Law lead to?",
        lambda a: all(norm(c) in norm(a) for c in CAREERS), "careers: the brochure's 8")
    ask("What are the entry requirements for the Master in Law?",
        lambda a: "450" in a and re.search(r"interview", a, re.I), "entry: TOEFL 450 + interview")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
