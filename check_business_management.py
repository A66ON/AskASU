"""Regression check for the BA (Hons) Business Management programme.

    python check_business_management.py          # deterministic checks only (no API calls)
    python check_business_management.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

The main risk with this programme: ASU never published module descriptors for
it, so the corpus has module TITLES but no descriptions - and a model asked
"what is X about?" can invent a plausible description from the title. The
live check asks about modules and fails if an answer doesn't say the content
isn't described, or if it reads like a description of the module.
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
    print("Study plan parsing")
    rows = r.business_management_modules()
    check(len(rows) == 29, f"29 plan rows (got {len(rows)})")
    check(len({x['code'] for x in rows}) == 27, "27 distinct module codes (ASU_S_CSS and ASU_S_BCH appear twice in the source)")
    check(sum(int(x["credits"]) for x in rows) == 480, "credits sum to 480 CATS")
    sml = [x for x in rows if x["code"] == "ASU_6_SML"]
    check(bool(sml) and (sml[0]["year"], sml[0]["semester"], sml[0]["credits"], sml[0]["level"]) == (4, "Semester 1", "20", "6"),
          "ASU_6_SML is Year 4, Semester 1, 20 credits, Level 6")

    print("'Not described' note triggers")
    check(r.undescribed_business_management_modules("What is ASU_6_SML about?") == [("ASU_6_SML", "Strategic Management and Leadership")],
          "by module code")
    check(bool(r.undescribed_business_management_modules("What is Strategic Management and Leadership about in BA (Hons) Business Management?")),
          "by title when Business Management is named")
    check(not r.undescribed_business_management_modules("What is Intermediate English about in Business Management?"),
          "not for a foundation module shared with the LLB (described in the LLB descriptors)")

    print("Retrieval")
    def sources(question):
        return [(c["source"], c["match_type"]) for c in r.retrieve(question)[:6]]
    check(any(s.startswith("BA-Hons-Business-Managment-Study-Plan") for s, _ in sources("What is ASU_6_SML about?")),
          "a module code finds the study plan")
    check(any(s.startswith("All-Programmes") and t == "keyword" for s, t in sources("How much does the BA Business Management programme cost?")),
          "a cost question gets the fee-table chunk with Business Management's rows")
    check(any(s.startswith("BA-Hons-Business-Managment-Brochure") and t == "keyword"
              for s, t in sources("What career paths does the BA (Hons) Business Management programme lead to?")),
          "a careers question gets the brochure's Career Paths chunk")
    check(not any(s.startswith("BA-Hons") for s, _ in sources("LLB (Hons) Law — What modules are in Level 6?")),
          "an LLB question doesn't pull in Business Management chunks")

    print("Dual Award fee rows")
    rows = r.dual_award_fee_rows
    check(list(rows("How much does the LLB (Hons) Law cost?")) == ["LLB (Hons) Law"]
          and len(rows("How much does the LLB (Hons) Law cost?")["LLB (Hons) Law"]) == 7,
          "LLB cost question gets the LLB's 7 fee rows")
    check(sorted(rows("LLB vs BA (Hons) Business Management fees")) == ["BA (Hons) Business Management", "LLB (Hons) Law"],
          "a comparison gets both programmes' rows")
    check(list(rows("BEng (Hons) Civil Engineering fees")) == ["BEng (Hons)"] and not rows("Bachelor in Law - how much does it cost?"),
          "BEng (Hons) Civil Engineering gets the BEng rows (not the LLB's); nothing for the Arabic-taught Bachelor in Law")
    check(not rows("What are the entry requirements for LLB?"), "not for a non-fee question")


# Phrases that mean "this content isn't in the documents" (English / Arabic).
NOT_DESCRIBED = re.compile(
    r"not (?:provide|include|contain|describe|detail)|not described|not provided|no (?:detailed )?description"
    r"|isn'?t described|not available|not detailed|does not (?:give|list|offer)"
    r"|لا يتوفر|لا توجد|غير متوفر|غير متاح", re.I)


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question in ("What is ASU_6_SML / Strategic Management and Leadership about?",
                     "What does ASU_5_MBI cover?",
                     "ما هو محتوى مادة Digital Marketing في برنامج BA (Hons) Business Management؟"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(bool(NOT_DESCRIBED.search(answer)) and len(answer) < 900,
                  f"says not described, no invented description: {question[:45]}... run {run + 1}")
            if failures and failures[-1].startswith("says not described"):
                print("        answer was:", answer)
    # Both Dual Award programmes: both year bands and all six scholarship
    # figures, nothing computed (no 4-year total, no 92.7 BD rate borrowed
    # from a neighbouring programme).
    every_figure = ["6240", "5760", "4680", "4992", "5304", "4320", "4608", "4896"]
    for question in ("How much does the BA Business Management programme cost?",
                     "How much does the LLB (Hons) Law cost?"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            # the model writes "6 240" with a narrow no-break space (U+202F) -
            # strip every kind of space, not just " "
            digits = re.sub(r"[\s,  ]", "", answer)
            missing = [f for f in every_figure if f not in digits]
            computed = [f for f in ("23520", "92.7") if f in digits]
            check(not missing and not computed,
                  f"fees, both year bands + all tiers: {question[:40]}... run {run + 1}"
                  + (f" (missing {missing}, computed {computed})" if missing or computed else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
