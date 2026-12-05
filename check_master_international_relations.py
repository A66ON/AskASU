"""Regression check for the Master in International Relations (taught in Arabic; documents in English).

    python check_master_international_relations.py          # deterministic checks only (no API calls)
    python check_master_international_relations.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -Brochure (text layer; sidebar / badge strip / Career
Paths fixed), -Study-Plan (one image-only page, transcribed), -Course-
Descriptions (OCR'd, clean, code-first headings). Points this checks:
  - 16 codes, all described: 7 compulsory (POL611, INT611, POL641, INT612,
    INT621, INT631, POL642), INT699 Thesis (9 h), INT698 Applied Project
    (6 h), a 7-course elective pool. Thesis track = 2 elective slots (the
    pool's "Group 1 (6 Cr)" label), Applied Project track = 3.
  - Source quirks kept as printed: "Group 1 (6 Cr)" with no Group 2;
    POL642 "Diplomatic and Consular Relations E" (trailing E, both files).
  - Routing: its own programme (family with the Bachelor in Political
    Science - same department, POL codes).
  - Fees: in NO document (no fee table / Handbook / ADMIN-17 row - the
    Handbook's "Master in Political Science" is not assumed to be it; no fee
    section in the brochure) - a stopgap note gives the Master-wide fees.
"""
import os
import re
import sys

import retrieve as r

failures = []
MIR = "Master-in-International-Relations"
COMPULSORY = ["POL611", "INT611", "POL641", "INT612", "INT621", "INT631", "POL642"]
ELECTIVES = ["POL644", "INT613", "INT614", "INT622", "POL645", "POL646", "POL643"]
CAREERS = ["Diplomatic at the Ministry of Foreign Affairs", "Government Sector Officer",
           "Officer in Regional and International Organizations", "Political, strategic, or security advisor",
           "Expert in international or geopolitical affairs", "Researcher or strategic analyst in research centres",
           "Officer at the Shura Council or the Council of Representatives",
           "Lecturer or researcher in Political Science and International Relations"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(part):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == f"{MIR}-{part}.pdf")


def deterministic():
    print("Study plan and descriptions")
    plan = _doc("Study-Plan")
    rows = re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: ([A-Z]{3}\d{3})", plan)
    check(rows == ["POL611", "INT611", "POL641", "INT612", "INT621", "INT631", "POL642", "INT699", "INT698"],
          "schedule: 7 compulsory + INT699 + INT698, in order")
    check(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", plan) == ELECTIVES, "7-course elective pool")
    check("Group 1 (6 Cr)" in plan and "Thesis track has 2 elective slots" in plan, "'Group 1 (6 Cr)' kept and explained")
    check("INT699 Thesis - 9 credit hours" in plan and "INT698 Applied Project - 6 credit hours" in plan,
          "Thesis 9 h, Applied Project 6 h")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in COMPULSORY + ELECTIVES + ["INT699", "INT698"]), "all 16 codes described")
    check(r.build_code_glossary().get("POL 642") == "Diplomatic and Consular Relations E", "POL642's trailing E kept")

    print("Brochure")
    br = _doc("Brochure")
    check("Programme Coordinator: Dr. Khaled AL Mhasneh" in br and "Language of Study: Arabic" in br
          and "Total Credit Hours: 36 Credit Hours" in br, "programme boxes and contacts rejoined")
    check(all(f"{i}. {c}" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 8, in order")
    entry = br[br.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 6 and "minimum score\nof 450" in entry, "6 entry requirements, TOEFL 450")
    check("3IN THE0" not in br and not re.search(r"\bBD\b|scholarship", br, re.I), "badge strip dropped; no fee section (known)")

    print("Routing, retrieval, fees")
    check(r._detect_program_prefix("What is the Master in International Relations?")[0] == (MIR,), "routes to itself")
    top = r.retrieve("Which electives can I choose in the Master in International Relations?")
    check(any("Elective: POL644" in c["text"] for c in top), "elective question gets the pool")
    top = r.retrieve("What are the entry requirements for the Master in International Relations?")
    check(any("TOEFL" in c["text"] and c["source"].startswith(MIR) for c in top), "entry question gets the TOEFL chunk")
    check(not r.programme_fee_lines("How much does the Master in International Relations cost?"),
          "no fee lines (none documented; not the Political Science ones)")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    norm = lambda s: " ".join(s.lower().replace("’", "'").split())

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("Which electives can I choose in the Master in International Relations?",
        lambda a: sum(c in a.replace(" ", "") for c in ELECTIVES) >= 6, "electives: the 7-course pool")
    ask("How many electives do I take on the thesis track of the Master in International Relations?",
        lambda a: re.search(r"\b(?:two|2)\b", a, re.I), "thesis track: 2 electives")
    ask("How much does the Master in International Relations cost?",
        lambda a: re.search(r"not (?:listed|included|provided|available|specified|in the)|do(?:es)? not (?:include|list|contain|provide|have)", a, re.I)
        and not re.search(r"2[,\s]?595|1[,\s]?297|92\.7|\b(?:20|10)\s?%", a), "fees: not listed, nothing borrowed")
    # answers paraphrase the roles ("government sector officer roles") -
    # match each by its distinctive words
    role_words = ["ministry of foreign affairs", "government sector", "regional and international organi",
                  "security advis", "geopolitical", "research cent", "shura council", "political science and international"]
    ask("What career paths does the Master in International Relations lead to?",
        lambda a: sum(w in norm(a) for w in role_words) >= 7, "careers: the brochure's 8")
    ask("What TOEFL score do I need for the Master in International Relations?", lambda a: "450" in a, "TOEFL 450")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
