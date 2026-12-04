"""Regression check for BEng (Hons) Civil Engineering (Bridging) - Dual Award w/ LSBU.

    python check_civil_engineering_bridging.py          # deterministic checks only (no API calls)
    python check_civil_engineering_bridging.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A clean programme: all 23 credit-bearing modules have a description in its
own descriptor file (code-first headings, "ASU_5_AEM Advanced Engineering
Mathematics"). The risks are routing ones: "bridging" alone means the CS
Bridging programme and "civil engineering" alone the main 4-year BEng; the
HEC courses (ASU_S_HUR/ALA/ALN/BCH) are described under the same codes in
the Mechanical/Electrical descriptors; and there is NO Bridging fee table in
the corpus (a gap for the fees pass), so fee answers must say so instead of
quoting the 4-year BEng figures.
"""
import os
import re
import sys

import retrieve as r

failures = []


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.civil_bridging_modules()
    check(len(plan) == 23, f"23 credit-bearing plan rows (got {len(plan)})")
    described = r._descriptor_headings(r.CB_PREFIX)
    check(set(plan) == set(described), f"all 23 described, 1:1 (missing {sorted(set(plan) - set(described))})")
    check(set(r.civil_bridging_hec_courses()) == {"ASU_S_HUR", "ASU_S_ALA", "ASU_S_BCH"}, "3 HEC rows parsed")
    text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith("Civil-Engineering-Bridging-3-4"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) credits", text)) == 240, "credits add up to 240")
    check(r._program_label("Civil-Engineering-Bridging-1-5-8.pdf") == "BEng Hons Civil Engineering Bridging",
          "one programme label for all three files")

    print("Routing")
    check(r._detect_program_prefix("Civil Engineering Bridging programme entry requirements")[0] == ("Civil-Engineering-Bridging",),
          "'civil' + 'bridging' -> Civil Bridging (not CS Bridging, not main Civil)")
    check(r._detect_program_prefix("Bachelor of Computer Science Bridging Programme")[0] == ("Bachelor-Computer-Science-Bridging",),
          "'bridging' alone is still CS Bridging")
    check(not r.undescribed_modules("What is Geotechnical Engineering in the Civil Engineering Bridging programme?"),
          "no main-Civil 'not described' note on a Bridging question (title collision with ASU_6_GTC)")
    check(r.asu_codes_named_by_title("What is Foundations about in the Civil Engineering Bridging programme?") == {"ASU_6_FDS"},
          "one-word title maps to its code")
    check(not r.dual_award_fee_rows("How much does the Civil Engineering Bridging programme cost?"),
          "Bridging fee question does NOT get the 4-year BEng fee rows")
    top = [c["source"] for c in r.retrieve("What is ASU_6_PRJ about?")[:6]]
    check(not any(s.startswith("BEng-Hons-Mechanical") for s in top), "ASU_6_PRJ doesn't pull in Mechanical's old 'Project'")
    entry = r.retrieve("Civil Engineering Bridging - what are the entry requirements?")[:8]
    check(any("IELTS" in c["text"] for c in entry), "entry question gets the IELTS 6.0 chunk")


NOT_FOUND = re.compile(r"not (?:listed|included|available|provided|in the)|isn['’]?t (?:listed|included)|no fee|"
                       r"do(?:es)? not (?:include|have|list|contain|provide) (?:a |any )?fee", re.I)


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question, words in (("What is ASU_5_AEM about?", ["advanced", "mathematics"]),
                            ("What is ASU_6_PRJ about?", ["plan", "report"]),
                            ("What is Theory of Structures about in the Civil Engineering Bridging programme?", ["stiffness"]),
                            ("ما هو محتوى مادة Foundations في برنامج الهندسة المدنية (التجسير)؟", ["الأساسات"])):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            # ASU_6_PRJ must not borrow Mechanical's "Project" (independent research, two semesters)
            blended = "PRJ" in question and re.search(r"independent research|two semesters", answer, re.I) is not None
            check(all(w.lower() in answer.lower() for w in words) and not blended,
                  f"real description: {question[:45]}... run {run + 1}")
            if failures and failures[-1].startswith("real description"):
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What are the entry requirements for the Civil Engineering Bridging programme?", client)[0]
        check("6.0" in answer and "diploma" in answer.lower(), f"entry: diploma + IELTS 6.0 - run {run + 1}")
    roles = ["Civil Engineer", "Structural Engineer", "Project Engineer", "Site Engineer", "Transportation Engineer",
             "Water Resources Engineer", "Environmental Engineer", "Construction Manager", "Geotechnical Engineer",
             "Infrastructure Consultant"]
    for run in range(runs):
        answer = chat.ask("What career paths does BEng (Hons) Civil Engineering (Bridging) lead to?", client)[0]
        missing = [x for x in roles if x.lower() not in answer.lower()]
        check(not missing, f"careers: the brochure's 10 roles - run {run + 1}" + (f" (missing {missing})" if missing else ""))
    for run in range(runs):
        answer = chat.ask("How much does the Civil Engineering Bridging programme cost?", client)[0]
        digits = re.sub(r"[\s,  ]", "", answer)
        borrowed = [f for f in ("6750", "7560", "6480") if f in digits]
        # mentioning the 4-year figures is fine if the answer says they're the
        # 4-year programmes' ("The fee tables you have show the 4-year BEng...")
        contrast = re.search(r"4.year|four.year|regular", answer, re.I) is not None
        says_missing = re.search(r"not (?:listed|included|available|provided|in the)|isn['’]?t (?:listed|included)|no fee",
                                 answer, re.I) is not None
        ok = says_missing and (not borrowed or contrast)
        check(ok, f"fees: 'not in the documents', no 4-year BEng figures as its own - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
