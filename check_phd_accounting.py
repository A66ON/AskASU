"""Regression check for the PhD in Accounting (taught in Arabic; documents in English).

    python check_phd_accounting.py          # deterministic checks only (no API calls)
    python check_phd_accounting.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Second PhD programme, same layout as the PhD in Business Administration: 9
compulsory (27 credit hours) + 3 of a 10-course elective pool (9) + PAC799
Doctoral Dissertation (18) = 54. It shares four codes with the Business
Administration PhD, stored as separate chunks per programme (identical
descriptions) and with DIFFERENT status:
    PAC713 Managerial Accounting   - compulsory here, elective there
    PBA751 Strategic Management... - elective here, compulsory there
    PBA701 (both compulsory), PBA733 (both elective)
Naming a PhD must put that PhD's chunks first (code matches included), and
a shared code whose status differs gets a note. Known source error (left as
printed): PAC799's description says "in the field of business
administration". No PhD fee figures in the corpus (gap for the fees pass).
Also checks both PhD brochures' Career Paths lists, which were interleaved
3-column text until rewritten in SOURCE_TEXT_CORRECTIONS.
"""
import os
import re
import sys

import retrieve as r

failures = []
ACC = "PhD-in-Accounting"
BA = "PHD-in-Business-Administration"
COMPULSORY = {"PBA701", "PAC702", "PAC703", "PAC711", "PAC712", "PAC713", "PAC714", "PAC715", "PAC721"}
ELECTIVES = {"PAC716", "PAC717", "PAC718", "PAC719", "PAC722", "PAC723", "PAC724", "PAC725", "PBA733", "PBA751"}


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan (categorized tables)")
    text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(ACC + "-Study-Plan"))
    check(set(re.findall(r"(?m)^Compulsory: ([A-Z]{3}\d{3})", text)) == COMPULSORY, "9 compulsory courses")
    check(set(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", text)) == ELECTIVES, "10-course elective pool")
    check(len(re.findall(r"(?m)^Year 2, Semester \d: elective slot", text)) == 3, "3 elective slots (9 credit hours)")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check((COMPULSORY | ELECTIVES | {"PAC799"}) <= described, "all 20 codes described")
    desc_text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(ACC + "-Course-Descriptions"))
    check("field of business administration" in desc_text, "PAC799's 'business administration' source error is there (known)")
    brochure = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(ACC + "-Brochure"))
    check("Language of Study: Arabic" in brochure and "Programme Coordinator: Dr. Nadia Al-Shareeda" in brochure,
          "brochure keeps contacts AND the restored programme values")

    print("Shared codes: status by programme")
    status = r.phd_course_status()
    check(status["PAC713"] == {"PhD in Accounting": "compulsory", "PhD in Business Administration": "elective"},
          "PAC713: compulsory (Accounting) / elective (Business Administration)")
    check(status["PBA751"] == {"PhD in Accounting": "elective", "PhD in Business Administration": "compulsory"},
          "PBA751: elective (Accounting) / compulsory (Business Administration)")
    check([c for c, _ in r.phd_status_differences("Is PAC713 compulsory?")] == ["PAC713"]
          and not r.phd_status_differences("What is PBA701?"), "status note only for codes that differ")
    for code in ("PBA701", "PBA733", "PBA751", "PAC713"):
        srcs = {c["source"].split("-Course")[0] for c in r.load_all_chunks()
                if "Course-Descriptions" in c["source"] and code in c["text"]}
        check({ACC, BA} <= srcs, f"{code}: described in both PhDs' files (stored per programme, not deduplicated)")

    print("Routing")
    check(r._detect_program_prefix("PhD in Accounting entry requirements")[0] == (ACC,), "PhD + accounting -> PhD in Accounting")
    check(r._detect_program_prefix("What is Managerial Accounting in the PhD in Business Administration?")[0] == (BA,),
          "PhD + business administration (even with 'accounting' in a course name) -> PhD in Business Administration")
    check({ACC, BA} <= set(r._detect_program_prefix("What PhD programmes does ASU offer?")[0]),
          "bare PhD -> both (and the PhD in Public Law)")
    check(r._detect_program_prefix("Bachelor in Accounting entry requirements")[0] == ("Bachelor-of-Accounting",),
          "the Bachelor in Accounting still routes to itself")
    top = r.retrieve("Is PAC713 compulsory in the PhD in Accounting?")[:6]
    check(top[0]["source"].startswith(ACC) and any("Compulsory: PAC713" in c["text"] for c in top),
          "PAC713 + PhD in Accounting: its own chunks first, incl. 'Compulsory: PAC713'")
    top = r.retrieve("Is PAC713 compulsory in the PhD in Business Administration?")[:6]
    check(top[0]["source"].startswith(BA) and any("Elective: PAC713" in c["text"] for c in top),
          "PAC713 + PhD in Business Administration: its own chunks first, incl. 'Elective: PAC713'")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question, want in (("Is PAC713 compulsory or elective in the PhD in Accounting?", "compulsory"),
                           ("Is PAC713 compulsory or elective in the PhD in Business Administration?", "elective"),
                           ("Is Strategic Management and Planning compulsory in the PhD in Accounting?", "elective")):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            programme = re.search(r"PhD in (Accounting|Business Administration)", question).group(0)
            # the sentence about the asked programme must carry the right status
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if programme.lower() in s.lower()]
            ok = any(want in s.lower() and not (want == "compulsory" and "elective" in s.lower() and "compulsory" not in s.lower())
                     for s in sentences) or (want == "elective" and re.search(r"\bnot (?:a )?compulsory|elective", answer, re.I)
                                             and programme.lower() in answer.lower())
            check(bool(ok), f"{question[3:40]}... in {programme}: {want} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for prefix_q, roles in (("PhD in Accounting", ["Tax Accounts Manager", "Audit Manager", "Financial Analyst",
                                                    "Administrative & Financial Consultant", "Risk & Investment Expert",
                                                    "Assistant University Professor", "Financial Expert"]),
                            ("PhD in Business Administration", ["Chief Executive Officer", "Entrepreneur",
                                                                "Public Sector Management", "Private Sector Management",
                                                                "HRM, PR & Management", "Business Management Analyst",
                                                                "Administrative Affairs Expert & Researcher"])):
        for run in range(runs):
            answer = chat.ask(f"What career paths does the {prefix_q} lead to?", client)[0]
            norm = lambda s: " ".join(s.lower().replace("&", " and ").split())  # "&" and "and" alike
            # "HRM, PR & Management" may be written out ("Human Resource
            # Management, Public Relations, and Management")
            missing = [x for x in roles if norm(x) not in norm(answer)
                       and not (x == "HRM, PR & Management" and re.search(r"human resources? management", answer, re.I))]
            check(not missing, f"careers {prefix_q}: the brochure's list - run {run + 1}" + (f" (missing {missing})" if missing else ""))
            if missing:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("Which elective courses can I choose in the PhD in Accounting?", client)[0]
        found = sum(code in answer for code in ELECTIVES)
        check(found >= 8, f"elective pool listed ({found}/10 codes) - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does the PhD in Accounting cost?", client)[0]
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
