"""Regression check for the Master in Commercial Law (taught in Arabic; documents in English).

    python check_master_commercial_law.py          # deterministic checks only (no API calls)
    python check_master_commercial_law.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -Brochure (page 1 transcribed - a 4-rate statistics panel
interleaved into the Aims; page 2 Career Paths fixed), -Study-Plan (one
image-only page, transcribed; no elective table), -Course-Descriptions
(OCR'd, clean), plus its website Fees tab (standalone transcription).
Points this checks:
  - 15 codes, all described: 6 compulsory (ML601, MCL620, MCL621, MCL623,
    MCL624, MCL630), 8 electives (3 taken - 9 credit hours), MCL600 Thesis
    (9 h, Year 2 S1, prereq 21 h incl. ML601). "MCL600 Continuity in
    Thesis" (Year 2 S2, 0 h) is not a course.
  - Shared with the Master in Law (same codes, stored per programme, never
    de-duplicated across programmes): ML601, ML611, ML615, MCL620, MCL629.
    ML611 is compulsory in the Master in Law but an ELECTIVE here; MCL620 is
    compulsory here but Private-Law-path-only there - a note gives both.
  - The "10 Courses + Applied Project" option is only named - no row, code,
    credit hours or description anywhere: "not documented".
  - Fees: its own page - 144.2 BD, 1,297.8 / semester, 2,595.6 / year, 250
    BD registration, summer 144.2 x max 6 + 125, NO scholarships.
"""
import os
import re
import sys

import retrieve as r

failures = []
MCL = "Master-in-Commercial-Law"
COMPULSORY = ["ML601", "MCL620", "MCL621", "MCL623", "MCL624", "MCL630"]
ELECTIVES = ["MCL625", "MCL626", "MCL627", "MCL628", "MCL629", "MCL641", "ML611", "ML615"]
SHARED = ["ML601", "ML611", "ML615", "MCL620", "MCL629"]
CAREERS = ["Legal Advisor in Commercial Affairs", "Lawyer for Companies & Financial Institutions", "Commercial Arbitrator",
           "International Contracts Consultant", "Expert in Maritime & Aviation Law", "Commercial Law Researcher",
           "Corporate Legal Affairs Manager", "Legal Expert in Financial Markets", "University Lecturer"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(name):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == name)


def deterministic():
    print("Study plan and descriptions")
    plan = _doc(f"{MCL}-Study-Plan.pdf")
    rows = re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: ([A-Z]{2,3}\d{3})", plan)
    check(rows == ["ML601", "MCL620", "MCL621", "MCL630", "MCL623", "MCL624", "MCL600", "MCL600"],
          "schedule rows in order (MCL600 Thesis + Continuity)")
    check(re.findall(r"(?m)^Elective: ([A-Z]{2,3}\d{3})", plan) == ELECTIVES, "8 electives (from the descriptions)")
    check("MCL600 Continuity in Thesis - no credit hours" in plan and "not a separate course" in plan,
          "Continuity in Thesis: 0 credit hours, not a course")
    check("neither this plan nor the course descriptions has any Applied Project" in plan, "Applied Project gap stated")
    desc = _doc(f"{MCL}-Course-Descriptions.pdf")
    check(not re.search(r"(?i)applied project", desc), "no Applied Project in the descriptions (known gap)")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in COMPULSORY + ELECTIVES + ["MCL600"]), "all 15 codes described")

    print("Shared codes with the Master in Law")
    for code in SHARED:
        progs = r.programmes_printing_code(f"{code[:-3]} {code[-3:]}")
        check({"Master in Law", "Master in Commercial Law"} <= progs, f"{code}: in both programmes' documents (kept per programme)")
    check(set(r.MASTER_LAW_SHARED_STATUS) == {"ML 611", "MCL 620"}, "status differs for ML611 and MCL620 only")
    top = r.retrieve("Is ML611 compulsory in the Master in Commercial Law?")[:3]
    check(top[0]["source"].startswith(MCL), "ML611 + Commercial Law: its own chunks first")
    top = r.retrieve("Is ML611 compulsory in the Master in Law?")[:2]
    check(top[0]["source"].startswith("Master-in-Law-"), "ML611 + Master in Law: the Master in Law's chunks first")

    print("Brochure and routing")
    br = _doc(f"{MCL}-Brochure.pdf")
    check("Programme Coordinator: Dr. Mohanad AlSenori" in br and "Language of Study: Arabic" in br, "page 1 transcribed")
    check("Advisory Board Satisfaction Rate 93.80%" in br and "Rate\ncritical" not in br, "statistics panel separated")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 9, in order")
    entry = br[br.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 4 and "not less than 450" in entry, "4 entry requirements, TOEFL 450")
    check(r._detect_program_prefix("What is the Master in Commercial Law?")[0] == (MCL,), "routes to itself")
    check(r._detect_program_prefix("What is the Master in Law?")[0] == ("Master-in-Law",), "Master in Law unchanged")

    print("Fees")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Commercial Law cost?"))
    text = " ".join(lines.get("Master in Commercial Law", []))
    check(list(lines) == ["Master in Commercial Law"] and all(x in text for x in (
        "fees per credit hour: 144.2 BD", "first semester: 1,297.8 BD", "per year: 2,595.6 BD", "registration fees: 250 BD",
        "lists NO scholarships", "maximum 6 credit hours")), "own fee lines (no scholarships), not the Master in Law's")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    norm = lambda s: " ".join(s.lower().replace("&", " and ").split())

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("What is the Applied Project in the Master in Commercial Law?",
        lambda a: re.search(r"not (?:been )?(?:documented|described|defined|provided|included|listed|available|given)|"
                            r"do(?:es)? not (?:list|provide|include|give|describe|contain)|only (?:in )?name|only as a name|none of the documents|"
                            r"\bno course code\b", a, re.I),
        "Applied Project: not documented")
    ask("Which electives do I take in the Master in Commercial Law?",
        lambda a: sum(c in a.replace(" ", "") for c in ELECTIVES) >= 7 and re.search(r"\b(?:three|3)\b", a, re.I),
        "electives: 3 of the 8")
    ask("Is ML611 compulsory in the Master in Commercial Law?",
        lambda a: re.search(r"elective", a, re.I), "ML611 is an elective here")
    ask("How much does the Master in Commercial Law cost?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("2595.6", "250")) and not re.search(r"\b(?:20|10)\s?%", a),
        "fees: 2,595.6 BD/year, 250 BD, no scholarships")
    ask("What career paths does the Master in Commercial Law lead to?",
        lambda a: sum(norm(c) in norm(a) for c in CAREERS) >= 8, "careers: the brochure's 9")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
