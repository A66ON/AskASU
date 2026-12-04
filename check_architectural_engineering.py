"""Regression check for the BEng (Hons) Architectural Engineering programme (new curriculum).

    python check_architectural_engineering.py          # deterministic checks only (no API calls)
    python check_architectural_engineering.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Like Civil Engineering: the site's "current" Module Descriptors link serves
the OLD curriculum (not ingested), so the new plan's modules have no
description - except what they share by code AND title with Mechanical
Engineering's descriptors (ASU_4_EMM, ASU_5_INS Internship, the HEC
requirements). The brochure's "150 Credit Hours / 49 Courses" is the old
curriculum's: course-count questions must say the count is unconfirmed.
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
    print("Study plan (transcription)")
    modules = r.architectural_engineering_modules()
    check(len(modules) == 28, f"28 plan rows (got {len(modules)})")
    check({"ASU_5_AD1", "ASU_5_AD2", "ASU_6_AD3"} <= set(modules), "codes with digits parsed (AD1/AD2/AD3)")
    text = next(d["text"] for d in r._document_texts() if d["source"].startswith("BEng-Hons-Architactural-Engineering-Study-Plan"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) CATS", text)) == 480, "CATS add up to 480")
    own = next(o for p, _, o, _ in r._programmes_without_descriptors() if "Architectural" in p)
    check(len(own) == 23 and "ASU_4_EMM" not in own and "ASU_5_GBM" in own,
          f"23 undescribed; ASU_4_EMM described via Mechanical's descriptors (got {len(own)})")

    print("Routing")
    check([c for _, c, _ in r.undescribed_modules("What is ASU_5_GBM / CAD Graphics and BIM about?")] == ["ASU_5_GBM"],
          "GBM -> not described")
    check([c for _, c, _ in r.undescribed_modules("What is Architectural Design 2 about in BEng (Hons) Architectural Engineering?")]
          == ["ASU_5_AD2"], "by title when Architectural Engineering is named")
    check(any(c["source"].startswith("BEng-Hons-Architactural-Engineering-Brochure") and c["match_type"] == "keyword"
              for c in r.retrieve("What career paths does BEng (Hons) Architectural Engineering lead to?")[:6]),
          "careers question gets the Career Paths chunk")
    check(list(r.dual_award_fee_rows("How much does BEng (Hons) Architectural Engineering cost?")) == ["BEng (Hons)"],
          "cost question gets the shared BEng fee rows")


NOT_DESCRIBED = re.compile(
    r"not (?:provide|include|contain|describe|detail)|not described|not provided|no (?:detailed )?description"
    r"|isn'?t described|not available|does not (?:give|list|offer)|لا يتوفر|لا توجد|غير متوفر|غير متاح", re.I)


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question in ("What is ASU_5_GBM / CAD Graphics and BIM about?",
                     "What is the Architectural Design 2 module about in BEng (Hons) Architectural Engineering?"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(bool(NOT_DESCRIBED.search(answer)) and len(answer) < 900,
                  f"not described: {question[:45]}... run {run + 1}")
    roles = ["Architectural Engineer", "Structural Engineer", "Building Services Engineer", "BIM Specialist",
             "Construction Project Manager", "Sustainable Design Consultant", "Urban Development Engineer",
             "Design & Planning Engineer", "Environmental Building Consultant", "Facility Design Engineer"]
    for run in range(runs):
        answer = chat.ask("What career paths does the BEng (Hons) Architectural Engineering programme lead to?", client)[0]
        missing = [x for x in roles if x.lower() not in answer.lower()]
        check(not missing, f"careers: the brochure's 10 roles - run {run + 1}" + (f" (missing {missing})" if missing else ""))
    for run in range(runs):
        answer = chat.ask("How many courses is Architectural Engineering?", client)[0]
        check(re.search(r"not (?:confirmed|definitively|clearly)|unconfirmed", answer, re.I) is not None
              and "49" in answer and "24" in answer, f"course count: not confirmed + 49 + 24 - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does BEng (Hons) Architectural Engineering cost?", client)[0]
        digits = re.sub(r"[\s,  ]", "", answer)
        need = ["7560", "6480", "5670", "6048", "6426", "4860", "5184", "5508"]
        check(all(n in digits for n in need), f"fees: both bands + all tiers - run {run + 1}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
