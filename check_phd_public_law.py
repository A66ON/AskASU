"""Regression check for the PhD in Public Law (taught in Arabic; documents in English).

    python check_phd_public_law.py          # deterministic checks only (no API calls)
    python check_phd_public_law.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Third PhD programme: 9 required courses (27 credit hours) + 3 of an 8-course
elective pool (9) + PPL799 Doctoral Dissertation (18) = 54. No codes shared
with the other two PhDs. Points this checks:
  - PRL701 Research Seminar in Comparative Law has a different prefix (PRL,
    not PPL) but is a course of this programme - it must resolve to its own
    description and plan row.
  - The printed plan's "ASU Credit" column shows 10 for every course (its
    NQF Level column 3) - apparently swapped; answers must give 3 credit hours.
  - PPL704 "Advanced Studies in Media Legislation": its printed description
    is PBA733 Insurance and Risk Management's text. HELD BACK (removed at
    extraction) pending Omar's decision - the course has its plan row only.
  - No PhD fee figures anywhere in the corpus (gap for the fees pass).
"""
import os
import re
import sys

import retrieve as r

failures = []
PL = "PhD-in-Public-Law"
ACC = "PhD-in-Accounting"
BA = "PHD-in-Business-Administration"
REQUIRED = {"PRL701", "PPL741", "PPL731", "PPL732", "PPL742", "PPL751", "PPL702", "PPL761", "PPL703"}
ELECTIVES = {"PPL733", "PPL734", "PPL763", "PPL762", "PPL743", "PPL752", "PPL704", "PPL771"}
CAREERS = ["Judge", "Lawyer", "Specialised International Arbitrator", "Specialised Legal Consultant",
           "Legal Expert for Human Rights & International Organisations", "Assistant University Professor",
           "Legal Advisor in Finance, Banking & Insurance Sectors"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _text(part):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(f"{PL}-{part}"))


def deterministic():
    print("Study plan")
    plan = _text("Study-Plan")
    schedule_codes = set(re.findall(r"(?m)^Year \d, Semester \d: ([A-Z]{3}\d{3})", plan))
    check(schedule_codes == REQUIRED | {"PPL799"}, "schedule: 9 required courses + PPL799")
    check(set(re.findall(r"(?m)^Elective: ([A-Z]{3}\d{3})", plan)) == ELECTIVES, "8-course elective pool")
    check(len(re.findall(r"(?m)^Year 2, Semester \d: elective slot", plan)) == 3, "3 elective slots (9 credit hours)")
    rows = re.findall(r"(?m)^(?:Year \d, Semester \d: [A-Z]{3}\d{3}|Elective: [A-Z]{3}\d{3}) .*", plan)
    check(rows and all("- 3 credit hours" in row for row in rows if "PPL799" not in row),
          "every course row says 3 credit hours (not the printed 10)")
    check("prerequisite PPL702" in plan, "PPL703's prerequisite PPL702")

    print("Descriptions")
    described = {c.replace(" ", "") for c in r.described_codes()}
    check((REQUIRED | ELECTIVES | {"PPL799"}) - {"PPL704"} <= described, "all codes except PPL704 described")
    check("PPL704" not in described, "PPL704's (wrong-subject) description is held back")
    desc = _text("Course-Descriptions")
    check("insurance" not in desc.lower(), "no insurance text in the Public Law descriptions")
    check("Prerequisite: 27 Credit Hours" in desc, "PPL799 description: 27 Credit Hours")

    print("Brochure")
    brochure = _text("Brochure")
    check("Language of Study: Arabic" in brochure and "Programme Coordinator: Dr. Amjad Al-Nagrash" in brochure
          and "Head of Department: Dr. Husein Bani Issa" in brochure, "contacts and programme values rejoined")
    check("Total Credit Hours: 54 Credit Hours" in brochure and "Study Period: 3 Years" in brochure, "3 years, 54 credit hours")
    check(all(f"{i}. {c}" in brochure for i, c in enumerate(CAREERS, 1)), "Career Paths list as the page shows it")
    check("›" not in brochure and "K th in e" not in brochure, "no guillemet apostrophes or badge-strip fragments")
    check("not less than 450" in brochure, "entry requirement: TOEFL 450")

    print("PRL701 (different prefix)")
    # PRL701 is in BOTH law PhDs (the PhD in Private Law too), so a bare code
    # question gets Public Law's description among the first few; naming the
    # programme puts its own description and plan row first
    top = r.retrieve("What is PRL701?")[:3]
    check(any(c["source"].startswith(f"{PL}-Course-Descriptions") and "PRL 701 Research Seminar" in c["text"] for c in top),
          "PRL701 (no programme named) -> Public Law's description in the top 3")
    top = r.retrieve("What is PRL701 in the PhD in Public Law?")[:4]
    check(top[0]["source"].startswith(f"{PL}-Course-Descriptions") and "PRL 701 Research Seminar" in top[0]["text"],
          "PRL701 + PhD in Public Law -> its own description first")
    check(any(c["source"].startswith(f"{PL}-Study-Plan") and "PRL701" in c["text"] for c in top), "PRL701 -> its plan row")
    check(r.codes_named_by_title("Tell me about Research Seminar in Comparative Law") == {"PRL 701"},
          "named by title -> PRL 701")

    print("PPL704 (decided: 'not described')")
    check(r.codes_named_by_title("What does Advanced Studies in Media Legislation cover?") == {"PPL 704"},
          "named by title -> PPL 704 (title from the plan row)")
    check(r.codes_named_by_title("What is Advanced Studies in Cybercrime Law?") == {"PPL 733"},
          "plan-only title variant -> PPL 733")
    top = r.retrieve("What does Advanced Studies in Media Legislation cover in the PhD in Public Law?")[:3]
    check(any("PPL704" in c["text"] for c in top), "by title: PPL704's plan row is in the context")

    print("Routing")
    check(r._detect_program_prefix("PhD in Public Law entry requirements")[0] == (PL,), "PhD + public law -> PhD in Public Law")
    check(set(r._detect_program_prefix("Is there a PhD in law?")[0]) == {PL, "PhD-in-Private-Law"},
          "PhD + plain 'law' -> both law PhDs")
    check(r._detect_program_prefix("PhD in Private Law entry requirements")[0] == ("PhD-in-Private-Law",),
          "'private law' does NOT fall into the Public Law rule")
    check(r._detect_program_prefix("PhD in Accounting entry requirements")[0] == (ACC,), "PhD + accounting still -> Accounting")
    check(r._detect_program_prefix("What is Managerial Accounting in the PhD in Business Administration?")[0] == (BA,),
          "PhD + business administration still -> Business Administration")
    check({ACC, BA, PL} <= set(r._detect_program_prefix("What PhD programmes does ASU offer?")[0]),
          "bare PhD -> all PhDs")
    check(r._detect_program_prefix("Bachelor in Law entry requirements")[0] == ("Bachelor-in-Law-AR",),
          "the Bachelor in Law still routes to itself")
    check(r._detect_program_prefix("LLB (Hons) Law fees")[0] == ("LLB-Hons-Law",), "the LLB still routes to itself")
    for q, part in (("Which elective courses can I choose in the PhD in Public Law?", "Study-Plan"),
                    ("What are the entry requirements for the PhD in Public Law?", "Brochure"),
                    ("What careers can I have after a PhD in law?", "Brochure")):
        top = r.retrieve(q)[:6]
        check(top[0]["source"].startswith(PL) and any(c["source"].startswith(f"{PL}-{part}") for c in top),
              f"{q[:45]}... -> Public Law {part} first")
    top = r.retrieve("What are the entry requirements for the PhD in Public Law?")
    check(any(c["source"].startswith(PL) and "not less than 450" in c["text"] for c in top),
          "entry requirements: the TOEFL 450 chunk is in the context (it has no heading of its own)")
    check(not r.dual_award_fee_rows("How much does the PhD in Public Law cost?")
          and not r.programme_fee_lines("How much does the PhD in Public Law cost?"),
          "PhD in Public Law fees: no LLB / Bachelor in Law fee rows attached")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    norm = lambda s: " ".join(s.lower().replace("&", " and ").replace("‑", "-").split())
    print(f"Live model checks ({runs} runs each)")
    for run in range(runs):
        answer = chat.ask("What is PRL701?", client)[0]
        # answers can be a bare one-liner ("PRL 701 is the Research Seminar in
        # Comparative Law.") - right course, no programme named; that's fine
        ok = "comparative law" in answer.lower() and "insurance" not in answer.lower()
        check(ok, f"PRL701: Research Seminar in Comparative Law - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    not_described = re.compile(r"not (?:been )?(?:described|provided|included|available|given)|no (?:detailed )?(?:course )?description|"
                               r"(?:does|do) not (?:provide|include|contain|give|describe|specify)|isn['’]?t described|"
                               r"none of [^.]* (?:provides?|describes?)|"
                               r"غير (?:مذكور|متوفر|متاح|موصوف|موضح)|لا (?:يوجد|توجد|يتوفر|تتوفر|تتضمن|تقدم|توفر)|ليس", re.I)
    for question in ("What is PPL704 about?",
                     "What does Advanced Studies in Media Legislation cover in the PhD in Public Law?",
                     "ما هو محتوى مقرر PPL704 في الدكتوراه في القانون العام؟"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = (not_described.search(answer) is not None
                  and not re.search(r"insurance|takaful|banking|تأمين|تكافل", answer, re.I)
                  # "does not include a course DESCRIPTION" is the right answer
                  and not re.search(r"no such course|does not (?:include|offer|have) a course(?! description)|لا يتضمن مقرر",
                                    answer, re.I))
            check(ok, f"PPL704 not described: {question[:40]}... run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("How many credit hours is PPL741 in the PhD in Public Law?", client)[0]
        ok = re.search(r"\b3\b|three|٣", answer) is not None and not re.search(r"\b10 credit", answer)
        check(ok, f"PPL741: 3 credit hours (not the printed 10) - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("Which elective courses can I choose in the PhD in Public Law?", client)[0]
        found = sum(code in answer.replace(" ", "") for code in ELECTIVES)
        check(found >= 7, f"elective pool listed ({found}/8 codes) - run {run + 1}")
        if found < 7:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What career paths does the PhD in Public Law lead to?", client)[0]
        missing = [c for c in CAREERS if norm(c.split(" for ")[0].split(" in ")[0]) not in norm(answer)]
        check(not missing, f"careers: the brochure's list - run {run + 1}" + (f" (missing {missing})" if missing else ""))
        if missing:
            print("        answer was:", " ".join(answer.split()))
    for question in ("What are the entry requirements for the PhD in Public Law?",
                     "ما هي شروط القبول في برنامج الدكتوراه في القانون العام؟"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            digits = answer.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
            ok = "450" in digits and not re.search(r"IELTS", answer)
            check(ok, f"entry requirements ({'Arabic' if question[0] > 'z' else 'English'}): TOEFL 450 - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("How much does the PhD in Public Law cost?", client)[0]
        # full fee coverage (every figure, no other PhD's) is in check_fees.py;
        # this keeps the language-switch regression (English question -> an
        # Arabic answer, 3 of 4 before the fix)
        ok = ("18630" in re.sub(r"[\s,  ]", "", answer) and not re.search(r"[؀-ۿ]", answer)
              and not re.search(r"\b(?:92\.7|160|6,?240|5,?760)\b", answer))
        check(ok, f"fees: in English, final cost 18,630 BHD, no LLB / Bachelor figures - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
