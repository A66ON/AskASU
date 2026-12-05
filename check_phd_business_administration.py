"""Regression check for the PhD in Business Administration (taught in Arabic; documents in English).

    python check_phd_business_administration.py          # deterministic checks only (no API calls)
    python check_phd_business_administration.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

First PhD programme. The study plan has a year-by-year schedule AND
categorized tables (Compulsory / Elective / Dissertation) - the categorized
one is the authoritative course list: 9 compulsory (27 credit hours) + 3 of
9 electives (9) + PBA799 Doctoral Dissertation (18) = 54. The schedule's
"Elective Course" rows (no code) are SLOTS filled from the elective pool -
never a course, never a gap. PAC713 (Managerial Accounting) has a different
prefix from the rest (PBA). No PhD fee figures in the corpus (gap for the
fees pass) - answers must say so, not quote the Bachelor's 92.700 BD.
"""
import os
import re
import sys

import retrieve as r

failures = []
COMPULSORY = {"PBA701", "PBA702", "PBA703", "PBA711", "PBA721", "PBA731", "PBA734", "PBA741", "PBA751"}
ELECTIVES = {"PBA712", "PBA713", "PBA722", "PBA733", "PBA742", "PBA752", "PBA753", "PBA761", "PAC713"}
PHD = ("PHD-in-Business-Administration",)


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _plan_text(page):
    return next(d for d in r._document_texts() if d["source"].startswith("PHD-in-Business-Administration-Study-Plan"))["text"]


def deterministic():
    print("Study plan (categorized tables = the authoritative list)")
    text = _plan_text(2)
    comp = set(re.findall(r"(?m)^Compulsory: ([A-Z]{3}\d{3})", text))
    elec = set(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", text))
    check(comp == COMPULSORY, f"9 compulsory courses (got {sorted(comp)})")
    check(elec == ELECTIVES, f"9-course elective pool incl. PAC713 (got {sorted(elec)})")
    hours = sum(int(h) for h in re.findall(r"(?m)^Compulsory: .* - (\d+) credit hours", text))
    check(hours == 27, f"compulsory credit hours = 27 (got {hours})")
    slots = re.findall(r"(?m)^Year 2, Semester \d: elective slot - (\d+) credit hours", text)
    check(len(slots) == 3 and sum(map(int, slots)) == 9, "3 elective slots in the schedule = 9 credit hours")
    check(27 + 9 + 18 == 54, "27 + 9 + 18 = 54 credit hours (the brochure's total)")

    print("Descriptions and elective-slot handling")
    described = {c.replace(" ", "") for c in r.described_codes() if c.startswith(("PBA", "PAC"))}
    # subset, not equality: the PhD in Accounting's PAC codes are described too
    check((COMPULSORY | ELECTIVES | {"PBA799"}) <= described, f"all 19 courses described (missing "
          f"{sorted((COMPULSORY | ELECTIVES | {'PBA799'}) - described)})")
    check(not [v for v in r.build_code_glossary().values() if "elective course" in v.lower()],
          "no glossary entry titled 'Elective Course'")
    check(not r.codes_named_by_title("What is the Elective Course in Year 2 of the PhD in Business Administration?"),
          "'Elective Course' isn't matched as a course title")

    print("Routing")
    check(r._detect_program_prefix("PhD in Business Administration entry requirements")[0] == PHD,
          "'PhD in Business Administration' -> the PhD (not the Bachelor)")
    check(r._detect_program_prefix("Bachelor of Business Administration entry requirements")[0]
          == ("Bachelor-of-Business-Administration",), "the Bachelor still routes to the Bachelor")
    for code in ("PBA701", "PAC713", "PBA799"):
        top = r.retrieve(f"What is {code} about?")[:3]
        check(any(c["source"].startswith("PHD-in-Business-Administration-Course-Descriptions") for c in top),
              f"{code} by code finds its description")
    electives_ctx = r.retrieve("Which elective courses can I choose in the PhD in Business Administration?")[:6]
    check(any("Elective: PAC713" in c["text"] for c in electives_ctx) and
          any("Elective: PBA761" in c["text"] for c in electives_ctx), "elective question gets the elective-pool chunks")


NOT_FOUND = re.compile(r"not (?:listed|included|available|provided|stated|in the)|isn['’]?t (?:listed|included)|"
                       r"do(?:es)? not (?:include|list|contain|provide)|no fee", re.I)


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question, words in (("What is PBA701 about?", ["research"]),
                            ("What is Managerial Accounting in the PhD in Business Administration?", ["accounting", "cost"]),
                            ("Tell me about the Doctoral Dissertation in the PhD in Business Administration.", ["dissertation", "committee"])):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = all(w in answer.lower() for w in words)
            check(ok, f"description: {question[:45]}... run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What is the Elective Course in Year 2 of the PhD in Business Administration?", client)[0]
        ok = re.search(r"choose|select|any one|from the (?:elective|list)|filled (?:by|with|from) (?:one|any)|"
                       r"one of the (?:\w+ )?elective", answer, re.I) is not None
        check(ok, f"elective slot = a choice from the pool, not a course - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("Which elective courses can I choose in the PhD in Business Administration?", client)[0]
        found = sum(code in answer for code in ELECTIVES) + sum(t in answer for t in ("Managerial Accounting", "Project Management"))
        ok = found >= 7 and not NOT_FOUND.search(answer)
        check(ok, f"elective pool listed - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("How much does the PhD in Business Administration cost?", client)[0]
        # full fee coverage (every figure, no other PhD's) is in check_fees.py
        ok = "18900" in re.sub(r"[\s,  ]", "", answer) and not re.search(r"[؀-ۿ]", answer)
        check(ok, f"fees: in English, final cost 18,900 BHD - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
