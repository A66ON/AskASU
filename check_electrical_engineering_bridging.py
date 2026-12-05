"""Regression check for BEng (Hons) Electrical and Electronic Engineering (Bridging) - Dual Award w/ LSBU.

    python check_electrical_engineering_bridging.py          # deterministic checks only (no API calls)
    python check_electrical_engineering_bridging.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A clean programme (12 modules, all described in its own descriptor file),
but EIGHT of its codes are old-curriculum codes for the 4-year Electrical
programme (ASU_5_TDP, EPE, ADC, ASU_6_DSD, PRO, AAE, IAE, CEN). The "old"
caveat must key off the programme VARIANT: named with the 4-year programme
-> "not in the current study plan"; named with the Bridging programme, or
no programme -> a current module, no caveat. ASU_5_POC is this plan's own
code (the 4-year plan's ASU_5_PRC is an alias of it). No Bridging fee table
in the corpus (gap for the fees pass).
"""
import os
import re
import sys

import retrieve as r

failures = []
EB = ("Electrical-Electronic-Engineering-Bridging",)
EE = "BEng (Hons) Electrical and Electronic Engineering"
OLD_HERE = {"ASU_5_TDP", "ASU_5_EPE", "ASU_5_ADC", "ASU_6_DSD", "ASU_6_PRO", "ASU_6_AAE", "ASU_6_IAE", "ASU_6_CEN"}
CAVEAT = re.compile(r"not (?:part of|in|included in|listed in)[^.]*current[^.]*study plan", re.I)


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.electrical_bridging_modules()
    check(len(plan) == 12, f"12 credit-bearing plan rows (got {len(plan)})")
    described = r._descriptor_headings(r.EB_PREFIX)
    check(set(plan) == set(described), f"all 12 described, 1:1 (mismatch {sorted(set(plan) ^ set(described))})")
    text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith("Electrical-Electronic-Engineering-Bridging02"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) credits", text)) == 240, "credits add up to 240")
    check(OLD_HERE <= set(plan) and OLD_HERE <= set(r.outdated_descriptions(r.EE_PREFIX)),
          "the 8 codes are in this plan AND on the 4-year programme's old list")

    print("Cross-variant 'old' logic")
    for code in sorted(OLD_HERE):
        check(not r.outdated_modules_asked(f"What is {code} about?"), f"bare {code}: not old")
        check(not r.outdated_modules_asked(f"What is {code} in the Electrical Engineering Bridging programme?"),
              f"{code} in Bridging context: not old")
        check(any(p == EE and c == code for p, c, _ in
                  r.outdated_modules_asked(f"What is {code} in BEng (Hons) Electrical and Electronic Engineering?")),
              f"{code} with the 4-year programme named: old")
    check(not r.outdated_modules_asked("What is Digital Systems Design in the BEng (Hons) Electrical and Electronic "
                                       "Engineering (Bridging) programme?"), "DSD by title, Bridging: not old")
    check(any(c == "ASU_6_DSD" for _, c, _ in
              r.outdated_modules_asked("What is Digital Systems Design in BEng (Hons) Electrical and Electronic Engineering?")),
          "DSD by title, 4-year: old")

    print("Routing")
    check(r._detect_program_prefix("Electrical Engineering Bridging programme entry requirements")[0] == EB,
          "'electrical' + 'bridging' -> Electrical Bridging")
    check(r._detect_program_prefix("How many courses is Electrical Engineering?")[0] == ("BEng-Hons-Electrical-and-Electronic-Engineering",),
          "'electrical engineering' alone is still the 4-year programme")
    check(r.programmes_of_asu_codes("What is ASU_5_POC?") == {r.EB_PREFIX}, "ASU_5_POC is this programme's own code")
    check(not r.dual_award_fee_rows("How much does the Electrical Engineering Bridging programme cost?"),
          "Bridging fee question does NOT get the 4-year BEng fee rows")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    cases = [
        ("What is Digital Systems Design in the Electrical and Electronic Engineering Bridging programme?", "cpld", False),
        ("What is ASU_6_IAE in the Electrical Engineering Bridging programme?", "commercial", False),
        ("What is Digital Systems Design in BEng (Hons) Electrical and Electronic Engineering?", "cpld", True),
        ("What is Innovation and Enterprise in BEng (Hons) Electrical and Electronic Engineering?", "commercial", True),
    ]
    for question, word, want_caveat in cases:
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            has_caveat = CAVEAT.search(answer) is not None
            # the descriptor's "commercial" is sometimes paraphrased as
            # "business" (seen 2 of ~20 runs) - the caveat is what's tested
            ok = (word in answer.lower() or (word == "commercial" and "business" in answer.lower())) \
                and has_caveat == want_caveat
            check(ok, f"{'4-year: caveat' if want_caveat else 'Bridging: no caveat'} - {question[8:45]}... run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What is ASU_5_POC about?", client)[0]
        check("feedback" in answer.lower() and "control" in answer.lower(), f"POC described - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("When do I take the Project in the Electrical Engineering Bridging programme?", client)[0]
        check(re.search(r"year\s*2|second year", answer, re.I) is not None, f"PRO: the plan's Year 2 - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does the Electrical Engineering Bridging programme cost?", client)[0]
        digits = re.sub(r"[\s,  ]", "", answer)
        borrowed = [f for f in ("6750", "7560", "6480") if f in digits]
        contrast = re.search(r"4.year|four.year|regular", answer, re.I) is not None
        says_missing = re.search(r"not (?:listed|included|available|provided|in the)|isn['’]?t (?:listed|included)|no fee|"
                                 r"do(?:es)? not (?:include|have|list|contain|provide) (?:a |any )?fee",
                                 answer, re.I) is not None
        ok = says_missing and (not borrowed or contrast)
        check(ok, f"fees: 'not in the documents' - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
