"""Regression check for the BEng (Hons) Civil Engineering programme (new curriculum).

    python check_civil_engineering.py          # deterministic checks only (no API calls)
    python check_civil_engineering.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

There are NO module descriptions for the new curriculum (ASU's "Module
Descriptors" link serves the old curriculum's, a different set of modules -
not ingested). A model asked "what is X about?" must say it isn't described,
not invent a description from the title.

The brochure says "150 Credit Hours / 49 Courses" - the OLD curriculum's
totals - while the new study plan has 28 rows (24 modules of 20 CATS + 4 of
0 CATS) and prints no module count. Until ASU confirms which is
right, the bot must say the course count is unconfirmed and give both.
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
    modules = r.civil_engineering_modules()
    check(len(modules) == 28, f"28 plan rows (got {len(modules)})")
    check(modules.get("ASU_6_IDP") == "Individual Graduation Project", "ASU_6_IDP is Individual Graduation Project")
    check("ASU_S_MA1" not in modules, "no old-curriculum codes (ASU_S_MA1)")
    text = next(d["text"] for d in r._document_texts() if d["source"].startswith("BEng-Hons-Civil-Engineering-Study-Plan"))
    cats = [int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) CATS", text)]
    check(sum(cats) == 480, f"CATS add up to 480 (got {sum(cats)})")

    print("'Not described' note")
    check([c for _, c, _ in r.undescribed_modules("What is ASU_6_IDP / Individual Graduation Project about?")] == ["ASU_6_IDP"],
          "by module code")
    check([c for _, c, _ in r.undescribed_modules("What is Soil Mechanics about in BEng (Hons) Civil Engineering?")] == ["ASU_5_SLM"],
          "by title when Civil Engineering is named")
    check(not r.undescribed_modules("What is Human Rights about in Civil Engineering?"),
          "not for the HEC requirements (described in the LLB descriptors)")

    print("Retrieval")
    def sources(question):
        return [(c["source"], c["match_type"]) for c in r.retrieve(question)[:6]]
    check(any(s.startswith("BEng-Hons-Civil-Engineering-Study-Plan") for s, _ in sources("What is ASU_6_IDP about?")),
          "a module code finds the study plan")
    check(any(s.startswith("BEng-Hons-Civil-Engineering-Brochure") and t == "keyword"
              for s, t in sources("What career paths does BEng (Hons) Civil Engineering lead to?")),
          "a careers question gets the Career Paths chunk")
    check(not any(s.startswith("LLB") for s, _ in sources("BEng (Hons) Civil Engineering - what modules are in Year 3?")),
          "'BEng (Hons)' doesn't pull in LLB chunks")
    check(list(r.dual_award_fee_rows("How much does BEng (Hons) Civil Engineering cost?")) == ["BEng (Hons)"],
          "a cost question gets the BEng fee rows")


NOT_DESCRIBED = re.compile(
    r"not (?:provide|include|contain|describe|detail)|not described|not provided|no (?:detailed )?description"
    r"|isn'?t described|not available|does not (?:give|list|offer)|none of [^.]*(?:give|provide)s? (?:a|any) description"
    r"|لا يتوفر|لا توجد|غير متوفر|غير متاح", re.I)


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    for question in ("What is ASU_6_IDP / Individual Graduation Project about?",
                     "What is the Soil Mechanics module about in BEng (Hons) Civil Engineering?"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(bool(NOT_DESCRIBED.search(answer)) and len(answer) < 900,
                  f"says not described, no invented description: {question[:45]}... run {run + 1}")
            if failures and failures[-1].startswith("says not described"):
                print("        answer was:", answer)
    for run in range(runs):
        answer = chat.ask("What career paths does the BEng (Hons) Civil Engineering programme lead to?", client)[0]
        roles = ["Civil Engineer", "Structural Engineer", "Project Engineer", "Site Engineer", "Transportation Engineer",
                 "Water Resources Engineer", "Environmental Engineer", "Construction Manager", "Geotechnical Engineer",
                 "Infrastructure Consultant"]
        missing = [x for x in roles if x.lower() not in answer.lower()]
        check(not missing, f"careers: the brochure's 10 roles - run {run + 1}" + (f" (missing {missing})" if missing else ""))

    # Decided with Omar (2026-12-04): until ASU confirms, the bot says the
    # course count is unconfirmed and gives both the brochure's 49 and what
    # the current plan lists - never a single count as fact.
    unconfirmed = re.compile(r"not (?:confirmed|definitively|clearly)|unconfirmed|غير مؤكد|غير محدد|غير موث|لا يمكن تحديد", re.I)
    for question in ("How many courses is Civil Engineering?", "كم عدد المواد في برنامج الهندسة المدنية؟"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            # Arabic diacritics stripped first: "غير مُؤكد" (with a damma) failed the pattern
            plain = re.sub(r"[ً-ْ]", "", answer)
            ok = bool(unconfirmed.search(plain)) and "49" in answer and "24" in answer
            check(ok, f"course count: 'not confirmed' + brochure's 49 + plan's 24 modules - {question[:30]}... run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
