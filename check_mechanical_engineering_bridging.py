"""Regression check for BEng (Hons) Mechanical Engineering (Bridging) - Dual Award w/ LSBU.

    python check_mechanical_engineering_bridging.py          # deterministic checks only (no API calls)
    python check_mechanical_engineering_bridging.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A clean programme (12 modules, all described in its own descriptor file),
but its plan uses codes that are OLD for the 4-year Mechanical plan
(ASU_5_END, ASU_5_INT, ASU_6_PRO) and ASU_6_IAE, which is old for
Electrical - so the per-programme "old module" logic must treat them as
current here. Its ASU_6_PRO descriptor says "Year 4" (4-year programme
wording); the Bridging plan has it in Year 2, First Semester. No Bridging
fee table in the corpus (gap for the fees pass).
"""
import os
import re
import sys

import retrieve as r

failures = []
MB = ("Mechanical-Engineering-Bridging",)


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.mechanical_bridging_modules()
    check(len(plan) == 12, f"12 credit-bearing plan rows (got {len(plan)})")
    described = r._descriptor_headings(r.MB_PREFIX)
    check(set(plan) == set(described), f"all 12 described, 1:1 (mismatch {sorted(set(plan) ^ set(described))})")
    text = "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith("Mechanical-Engineering-Bridging-3"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) credits", text)) == 240, "credits add up to 240")
    check(set(r.civil_bridging_hec_courses(r.MB_PREFIX)) == {"ASU_S_HUR", "ASU_S_ALA", "ASU_S_BCH"}, "3 HEC rows parsed")

    print("Routing")
    check(r._detect_program_prefix("Mechanical Engineering Bridging programme entry requirements")[0] == MB,
          "'mechanical' + 'bridging' -> Mechanical Bridging")
    check(r._detect_program_prefix("How many courses is Mechanical Engineering?")[0] == ("BEng-Hons-Mechanical-Engineering",),
          "'mechanical engineering' alone is still the 4-year programme")
    check(not r.outdated_modules_asked("What is ASU_6_IAE about?"), "bare ASU_6_IAE: not 'old'")
    check(not r.outdated_modules_asked("What is Innovation and Enterprise in the Mechanical Engineering Bridging programme?"),
          "IAE in Mechanical Bridging context: not 'old'")
    check(any(p.startswith("BEng (Hons) Electrical") for p, c, _ in
              r.outdated_modules_asked("What is Innovation and Enterprise in BEng Electrical and Electronic Engineering?")),
          "IAE in Electrical context: still 'old'")
    check(not r.outdated_modules_asked("What is ASU_6_PRO about?") and r.MB_PREFIX in r.programmes_of_asu_codes("What is ASU_6_PRO?"),
          "bare ASU_6_PRO: not 'old', owned by Mechanical Bridging (Electrical Bridging uses it too)")
    check(any(c == "ASU_6_PRO" for _, c, _ in r.outdated_modules_asked("BEng (Hons) Mechanical Engineering - what is ASU_6_PRO?")),
          "ASU_6_PRO named with the 4-year programme: still 'old' there")
    check(not r.dual_award_fee_rows("How much does the Mechanical Engineering Bridging programme cost?"),
          "Bridging fee question does NOT get the 4-year BEng fee rows")
    remedial = r._descriptor_headings(r.ME_PREFIX)
    check(all(c in remedial for c in ("ASU_4_DAP", "ASU_4_EMM", "ASU_4_IME", "ASU_4_ENC", "ASU_4_TAD", "ASU_4_IEE")),
          "the 6 Level-4 remedial courses are described (4-year Mechanical descriptors)")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for run in range(runs):
        answer = chat.ask("What is Innovation and Enterprise in the Mechanical Engineering Bridging programme?", client)[0]
        ok = "commercial" in answer.lower() and not re.search(r"not (?:in|part of|listed in)[^.]*current", answer, re.I)
        check(ok, f"IAE: described, not called old - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("When do I take the Project in the Mechanical Engineering Bridging programme?", client)[0]
        ok = re.search(r"Year\s*2|second year|year two", answer, re.I) is not None
        check(ok, f"PRO: the plan's Year 2 - run {run + 1}")
        if not ok:
            print("        answer was:", " ".join(answer.split()))
    for run in range(runs):
        answer = chat.ask("What are the entry requirements for the Mechanical Engineering Bridging programme?", client)[0]
        check("6.0" in answer and "diploma" in answer.lower(), f"entry: diploma + IELTS 6.0 - run {run + 1}")
    roles = ["Mechanical Engineer", "Manufacturing Engineer", "Automotive Engineer", "Maintenance Engineer", "HVAC Engineer",
             "Robotics Engineer", "Energy Systems Engineer", "Quality Assurance Engineer", "Industrial Engineer",
             "Product Design Engineer"]
    for run in range(runs):
        answer = chat.ask("What career paths does BEng (Hons) Mechanical Engineering (Bridging) lead to?", client)[0]
        missing = [x for x in roles if x.lower() not in answer.lower()]
        check(not missing, f"careers: the brochure's 10 roles - run {run + 1}" + (f" (missing {missing})" if missing else ""))
    for run in range(runs):
        answer = chat.ask("How much does the Mechanical Engineering Bridging programme cost?", client)[0]
        digits = re.sub(r"[\s,  ]", "", answer)
        borrowed = [f for f in ("6750", "7560", "6480") if f in digits]
        # mentioning the 4-year figures is fine if the answer says they're the
        # 4-year programmes' ("The fee tables you have show the 4-year BEng...")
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
