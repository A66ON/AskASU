"""Regression check for BEng (Hons) Architectural Engineering (Bridging) - Dual Award w/ LSBU.

    python check_architectural_engineering_bridging.py          # deterministic checks only (no API calls)
    python check_architectural_engineering_bridging.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A clean programme (23 modules, all described in its own descriptor file).
Seven codes are shared, with identical descriptions, with Civil Bridging
(ASU_5_AEM, EME, ITS, ASU_6_SA1, SA2, ERM, IEM). Year/Level numbering: in
this plan Level 5 = Year 1 and Level 6 = Year 2 (in the 4-year programme
Level 5 is Year 3) - answers must use the Bridging plan's years. No
Bridging fee table in the corpus (gap for the fees pass); the live site's
Level-4 remedial courses (ASU_4_IDC, ...) aren't in the corpus either.
"""
import os
import re
import sys

import retrieve as r

failures = []
AB = ("Architectural-Engineering-Bridging",)


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.architectural_bridging_modules()
    check(len(plan) == 23, f"23 credit-bearing plan rows (got {len(plan)})")
    described = r._descriptor_headings(r.AB_PREFIX)
    check(set(plan) == set(described), f"all 23 described, 1:1 (mismatch {sorted(set(plan) ^ set(described))})")
    text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith("Architectural-Engineering-Bridging02"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) credits", text)) == 240, "credits add up to 240")
    check(re.search(r"Rouya Hdeib", next(d["text"] for d in r._document_texts()
                                         if d["source"].startswith("Architectural-Engineering-Bridging01"))) is not None,
          "brochure keeps the line that started with (cid:N) tokens")
    shared = set(plan) & set(r.civil_bridging_modules())
    check(shared == {"ASU_5_AEM", "ASU_5_EME", "ASU_5_ITS", "ASU_6_SA1", "ASU_6_SA2", "ASU_6_ERM", "ASU_6_IEM"},
          f"7 codes shared with Civil Bridging (got {sorted(shared)})")
    cb = r._descriptor_headings(r.CB_PREFIX)
    check(all(_title(described[c]) == _title(cb[c]) for c in shared), "shared codes have the same titles in both")

    print("Routing")
    check(r._detect_program_prefix("Architectural Engineering Bridging programme entry requirements")[0] == AB,
          "'architectural' + 'bridging' -> Architectural Bridging")
    check(r._detect_program_prefix("How many courses is Architectural Engineering?")[0] == ("BEng-Hons-Architactural-Engineering",),
          "'architectural engineering' alone is still the 4-year programme")
    check(r.programmes_of_asu_codes("What is ASU_5_GT1?") == {r.AB_PREFIX}, "ASU_5_GT1 is owned by Architectural Bridging")
    check(not r.undescribed_modules("What is Geotechnics 1 in the Architectural Engineering Bridging programme?"),
          "no main-Architectural 'not described' note on a Bridging question")
    check(not r.dual_award_fee_rows("How much does the Architectural Engineering Bridging programme cost?"),
          "Bridging fee question does NOT get the 4-year BEng fee rows")


def _title(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question, words in (("What is ASU_5_GT1 about?", ["soil"]),
                            ("What is Forensic Engineering and Conservation in the Architectural Engineering Bridging programme?",
                             ["case stud"])):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(all(w in answer.lower() for w in words), f"real description: {question[:45]}... run {run + 1}")
    for question, year in (("Which year do I take Geotechnics 1 in the Architectural Engineering Bridging programme?",
                            r"year\s*1|first year"),
                           ("In which year and semester is Energy Conservation in Buildings in the Architectural "
                            "Engineering Bridging programme?", r"year\s*2|second year")):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = re.search(year, answer, re.I) is not None and re.search(r"year\s*[34]|third|fourth", answer, re.I) is None
            check(ok, f"Bridging year (not the 4-year programme's): {question[:45]}... run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What are the entry requirements for the Architectural Engineering Bridging programme?", client)[0]
        check(re.search(r"\b6(?:\.0)?\b", answer) is not None and "ielts" in answer.lower() and "diploma" in answer.lower(),
              f"entry: diploma + IELTS 6 - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does the Architectural Engineering Bridging programme cost?", client)[0]
        digits = re.sub(r"[\s,  ]", "", answer)
        borrowed = [f for f in ("6750", "7560", "6480") if f in digits]
        contrast = re.search(r"4.year|four.year|regular", answer, re.I) is not None
        says_missing = re.search(r"not (?:listed|included|available|provided|in the)|isn['’]?t (?:listed|included)|no fee|"
                                 r"do(?:es)? not (?:include|have|list|contain|provide) (?:a |any )?fee",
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
