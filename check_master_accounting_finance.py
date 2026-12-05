"""Regression check for the Master of Accounting and Finance (taught in Arabic; documents in English).

    python check_master_accounting_finance.py          # deterministic checks only (no API calls)
    python check_master_accounting_finance.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -1-2 (brochure; page 1 transcribed - a 5-rate statistics
panel interleaved into the Aims), -3 (study plan, one image-only page,
transcribed), -4-6 (course descriptions, OCR'd), plus its website Fees tab.

UNRESOLVED SOURCE CONFLICT (reported to Omar - needs ASU): the study plan
(version A) has BA602 Research Methods / BA603 Data Analytics and Decision
Making (the MBA's codes and titles) in Year 1 S1 and MAF604 / MAF658 as
electives; the course descriptions (version B) never describe BA602 / BA603,
describe MAF691 Methods of Scientific Research and Applied Statistics (the
Thesis prerequisite, not in the plan) and list MAF604 / MAF658 as compulsory.
Both add up to 36 credit hours. The bot gives version A, says how B
differs, and never uses the MBA's BA602 / BA603 descriptions for it.
Also: MAF698 (plan) = MAF699 (descriptions) Thesis - aliased; MAF697 Applied
Project has no description; ECO601 is shared with the MBA (elective in both).
"""
import os
import re
import sys

import retrieve as r

failures = []
MAF = "Master-of-Accounting-and-Finance"
DESCRIBED = ["MAF624", "MAF650", "MAF691", "MAF603", "MAF653", "MAF631", "MAF658", "MAF604", "MAF699",
             "MAF651", "MAF654", "ECO601", "MAF660", "MAF671"]
PLAN_ELECTIVES = ["ECO601", "MAF660", "MAF604", "MAF671", "MAF654", "MAF651", "MAF658"]
ELECTIVE_TITLES = ["Managerial Economics", "Advanced Audit", "Advanced Financial Analysis",
                   "Advanced Accounting Information Systems", "Islamic Finance", "Entrepreneurial Finance",
                   "Financial Risk Analysis and Management"]
CAREERS = ["Financial Analyst", "Investment Consultant", "Accounts Manager", "Tax Manager", "Project Finance Consultant",
           "Financial Risk Manager", "Stock Exchange Analyst", "University Lecturer", "Audit & Financial Control"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(name):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == name)


def deterministic():
    print("Study plan vs course descriptions (known conflict)")
    plan, desc = _doc(f"{MAF}-3.pdf"), _doc(f"{MAF}-4-6.pdf")
    rows = re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: ([A-Z]{2,3}\d{3})", plan)
    check(rows == ["BA602", "BA603", "MAF624", "MAF603", "MAF650", "MAF631", "MAF653", "MAF698", "MAF697"],
          "plan schedule (version A) in order")
    check(re.findall(r"(?m)^Elective: ([A-Z]{2,3}\d{3})", plan) == PLAN_ELECTIVES, "plan: 7 electives incl. MAF604, MAF658")
    check("SOURCE INCONSISTENCY" in plan and "MAF691" in plan, "the conflict is stated in the plan transcription")
    check(not re.search(r"BA\s?60[23]", desc) and "MAF691 - Methods of Scientific Research" in desc,
          "descriptions: no BA602 / BA603; MAF691 described")
    comp = desc[desc.find("Programme Compulsory Courses"):desc.find("Programme Electives Courses")]
    check(all(c in comp for c in ("MAF658", "MAF604", "MAF691")), "descriptions list MAF658 / MAF604 / MAF691 as compulsory")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in DESCRIBED), "all 14 description codes described")
    check("MAF698" in described and "MAF697" not in described, "MAF698 aliased to MAF699; MAF697 undescribed")
    check({c["source"] for c in r.exact_code_matches("What is MAF698?")} >= {f"{MAF}-3.pdf", f"{MAF}-4-6.pdf"},
          "a MAF698 question gets both the plan row and MAF699's description")
    check({"Master in Business Administration", "Master of Accounting and Finance"} <= r.programmes_printing_code("ECO 601"),
          "ECO601 in both the MBA and this programme (kept per programme)")
    check(r.build_code_glossary().get("MAF 658") == "Financial Risk Analysis and Management", "MAF658 title spelled correctly")

    print("Brochure, routing, fees")
    br = _doc(f"{MAF}-1-2.pdf")
    check("Programme Coordinator: Dr. Ammar Al-Sammarraee" in br and "Advisory Board Satisfaction Rate 100.00%" in br,
          "page 1 transcribed")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 9, in order")
    check("not less than 450" in br, "TOEFL 450")
    det = lambda q: (r._detect_program_prefix(q) or [None])[0]
    check(det("What is the Master of Accounting and Finance?") == (MAF,), "routes to itself, not BAF")
    check(det("What is the Bachelor in Accounting and Finance?") == ("Bachelor-in-Accounting-and-Finance",), "BAF unchanged")
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master of Accounting and Finance cost?"))
    text = " ".join(lines.get("Master of Accounting and Finance", []))
    check(list(lines) == ["Master of Accounting and Finance"] and all(x in text for x in (
        "per year: 2,595.6 BD", "registration fees: 250 BD", "20% for graduates of ASU", "10% for other applicants",
        "ASU fee table note (all Master programmes): Summer term")),
        "own fee lines (20% / 10%) + the Master-wide summer note; not BAF's")
    check([l for l, *_ in r.programme_fee_lines("How much does the Bachelor in Accounting and Finance cost?")]
          == ["Bachelor in Accounting and Finance"], "BAF fee lines unchanged")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask("What are the compulsory courses in the Master of Accounting and Finance?",
        lambda a: all(c in re.sub(r"\s", "", a) for c in ("BA602", "MAF603", "MAF631", "MAF653", "MAF691")),
        "compulsory: version A in full, version B's MAF691 mentioned")
    ask("What is Research Methods in the Master of Accounting and Finance?",
        lambda a: "MAF691" in re.sub(r"\s", "", a) and re.search(r"not (?:been )?(?:described|confirmed|included|provided)", a, re.I),
        "research course: BA602 not described, MAF691 possibly intended (unconfirmed)")
    ask("Which electives can I choose in the Master of Accounting and Finance?",
        lambda a: sum(t.lower() in " ".join(a.split()).lower() for t in ELECTIVE_TITLES) >= 6
        and not re.search(r"Economics of Development|Corporate Governance|Financial Modelling", a, re.I),
        "electives: the real titles, none invented")
    ask("What is MAF697?", lambda a: re.search(r"not (?:been )?(?:described|included|provided|detailed)|no (?:course )?description|"
                                               r"do(?:es)? not (?:provide|include|contain|give) (?:a |any )?(?:detailed )?"
                                               r"(?:course )?description", a, re.I),
        "MAF697 Applied Project: not described")
    ask("How much does the Master of Accounting and Finance cost?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("2595.6", "250"))
        and re.search(r"\b20\s?%", a) and not re.search(r"2[,\s]?781|92\.7", a), "fees: 2,595.6 BD, 250 BD, 20% / 10%, not BAF's")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
