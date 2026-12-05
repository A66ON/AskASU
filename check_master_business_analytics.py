"""Regression check for the Master in Business Analytics (English-taught).

    python check_master_business_analytics.py          # deterministic checks only (no API calls)
    python check_master_business_analytics.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Added 2026-12-05: -Brochure (page 1 transcribed - its text layer drops
lines), -Study-Plan (one image-only page, transcribed), -Course-Descriptions
(OCR'd; "Title (CODE):" headings rewritten code-first). Points this checks:
  - 12 codes MBA601-MBA612, all described. Year 1: MBA601-604 (S1),
    MBA605-608 (S2); Year 2 S1: Applied Project option MBA609 + MBA610 +
    MBA611 (6 credit hours), Thesis option MBA610 + MBA612 (9 credit hours).
  - EARLY EXIT: a Postgraduate Certificate in Business Analytics (PGCert
    BusAn) after the 12 credit hours of Year 1 Semester 1 - new in the corpus.
  - MBA607's description heading prints "MABA607" / "Application": aliased
    (retrieve.CODE_ALIASES / TITLE_ALIASES) - one course.
  - Routing: its name contains "business analytics" - it must not get the
    Bachelor's Business Analytics TRACK (routing, fee lines, semester plan);
    its codes start with MBA but "MBA" means the Master in Business
    Administration.
  - Fees: not in the fee table / Handbook / ADMIN-17 or the brochure; its
    website Fees tab is transcribed (2026-12-05): 144.2 BD per credit hour,
    1,297.8 BD per semester, 2,595.6 BD per year, 250 BD registration, 20%
    (ASU graduates) / 10% (others) first semester only, summer 144.2 BD x
    max 6 + 125 BD, plus notes (36 credit hours only, no re-registration /
    remedial courses).
"""
import os
import re
import sys

import retrieve as r

failures = []
MBAN = "Master-in-Business-Analytics"
CODES = [f"MBA{n}" for n in range(601, 613)]
CAREERS = ["Data Analyst", "Business Intelligence Analyst", "Data Scientist", "Business Analyst", "Operations Analyst",
           "Marketing Analyst", "Supply Chain Analyst", "Risk Analyst", "Financial Analyst", "Fraud Analyst",
           "Research Analyst", "Consultant"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(part):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"] == f"{MBAN}-{part}.pdf")


def deterministic():
    print("Study plan and descriptions")
    plan, desc = _doc("Study-Plan"), _doc("Course-Descriptions")
    rows = re.findall(r"(?m)^Year \d, Semester \d(?: \([^)]*\))?: (MBA\d{3})", plan)
    check(rows == CODES[:8] + ["MBA609", "MBA610", "MBA611", "MBA610", "MBA612"], "schedule rows in order (MBA610 in both options)")
    check("PGCert BusAn" in plan and "12 credit hours during Year One, Semester One" in plan, "PGCert early exit after 12 credit hours")
    check("MBA611 Applied Project - 6 credit hours" in plan and "MBA612 Thesis - 9 credit hours" in plan,
          "Applied Project 6, Thesis 9 credit hours")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check(all(c in described for c in CODES), "all 12 codes described (headings rewritten code-first)")
    check("MABA607" in desc and "MABA 607" in r.described_codes(), "MABA607 kept visible and aliased to the described MBA607")
    check(any(c["source"].startswith(f"{MBAN}-Study-Plan") for c in r.exact_code_matches("What is MABA607?")),
          "a MABA607 question also gets MBA607's plan row")
    check(r.codes_named_by_title("What is Big Data Analytics and Application?") == {"MBA 607"}, "singular title -> MBA607")
    check(r.codes_named_by_title("What is Big Data Analytics in the Master in Computer Science?") == {"MCS 621"},
          "MCS621 'Big Data Analytics' unchanged")
    check(r.build_code_glossary().get("MBA 607") == "Big Data Analytics and Applications", "plan title canonical")

    print("Brochure")
    br = _doc("Brochure")
    check("Programme Coordinator: Dr. Mohammad Alaa" in br and "Language of Study: English" in br
          and "knowledge and cutting edge skills" in br, "page 1 transcribed (incl. the lines the text layer dropped)")
    check(all(f"{i}. {c}\n" in br for i, c in enumerate(CAREERS, 1)), "Career Paths: 12, in order")
    entry = br[br.find("Entry Requirements"):]
    check(len(re.findall(r"(?m)^\d\. ", entry)) == 6 and "(TOEFL) score\nof (500)" in entry, "6 entry requirements, TOEFL 500")

    print("Routing")
    detect = lambda q: (r._detect_program_prefix(q) or [()])[0]
    check(detect("What is the Master in Business Analytics?") == (MBAN,), "Master in Business Analytics -> itself, not the track")
    check(detect("What is the Business Analytics track?") == ("Business-Analytics-Track",), "the track unchanged")
    check(set(detect("Compare the Master in Business Analytics and the Business Analytics track")) == {MBAN, "Business-Analytics-Track"},
          "comparison -> both")
    check(detect("What is the Master in Business Administration?") == ("Master-in-Business-Administration",), "MBA unchanged")
    plans = r.get_semester_plan_for_text("What courses are in Year 3 of the Master in Business Analytics?")
    check(not any("Business-Analytics-Track" in s for s in plans), "no Bachelor track semester plan attached")
    top = r.retrieve("Can I exit the Master in Business Analytics early with a certificate?")
    check(any("PGCert" in c["text"] for c in top), "early-exit question gets the PGCert line")
    top = r.retrieve("What career paths does the Master in Business Analytics lead to?")
    check(any("Career Paths" in c["text"] and c["source"].startswith(MBAN) for c in top), "career question gets Career Paths")

    print("Fees")
    # its own website Fees tab (screenshot, transcribed 2026-12-05)
    lines = dict((l, x) for l, x, *_ in r.programme_fee_lines("How much does the Master in Business Analytics cost?"))
    text = " ".join(lines.get("Master in Business Analytics", []))
    check(list(lines) == ["Master in Business Analytics"] and all(x in text for x in (
        "fees per credit hour: 144.2 BD", "first semester: 1,297.8 BD", "per year: 2,595.6 BD", "registration fees: 250 BD",
        "FIRST SEMESTER ONLY", "20% for graduates of ASU", "10% for other applicants", "36 credit hours only")),
        "own fee lines: 144.2 / 1,297.8 / 2,595.6 BD, 250 BD, 20% / 10% first semester only, the extra notes")
    check([l for l, *_ in r.programme_fee_lines("How much does the Business Analytics track cost?")] == ["Business Analytics Track"],
          "the track's fee lines unchanged")
    check(round(144.2 * 9, 2) == 1297.8 and round(1297.8 * 2, 2) == 2595.6, "arithmetic: 144.2 x 9 = 1,297.8, x 2 = 2,595.6")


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

    ask("Can I exit the Master in Business Analytics early with a certificate?",
        lambda a: re.search(r"Postgraduate Certificate|PGCert", a, re.I) and re.search(r"\b12\b|twelve", a, re.I),
        "PGCert early exit after 12 credit hours")
    ask("What is MABA607?", lambda a: re.search(r"big\s+data", a, re.I), "MABA607 -> Big Data Analytics and Applications")
    ask("How much does the Master in Business Analytics cost?",
        lambda a: all(x in re.sub(r"[\s, ]", "", a) for x in ("2595.6", "250"))
        and re.search(r"\b20\s?%", a) and re.search(r"\b10\s?%", a) and not re.search(r"2[,\s]?781|92\.7", a),
        "fees: 2,595.6 BD/year, 250 BD, 20% / 10% - nothing from the Bachelor track")
    ask("How many credit hours is the thesis in the Master in Business Analytics?",
        lambda a: re.search(r"\b9\b|nine", a, re.I), "thesis: 9 credit hours")
    ask("What career paths does the Master in Business Analytics lead to?",
        lambda a: all(norm(c) in norm(a) for c in CAREERS), "careers: the brochure's 12")
    ask("What TOEFL score do I need for the Master in Business Analytics?",
        # 450 may appear only as the Student Handbook's general master's rule
        lambda a: "500" in a and not any("450" in s and not re.search(r"handbook|general", s, re.I)
                                         for s in re.split(r"(?<=[.!?])\s+", a)),
        "TOEFL 500 (the Handbook's general 450 only named as such)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
