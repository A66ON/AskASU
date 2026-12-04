"""Regression check for the BEng (Hons) Electrical and Electronic Engineering programme (new curriculum).

    python check_electrical_engineering.py          # deterministic checks only (no API calls)
    python check_electrical_engineering.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A PARTIAL gap, like Mechanical Engineering: the descriptor document is the
old curriculum's, but some codes carried over (ASU_4_DAP, ASU_4_EMM,
ASU_4_ENC, ASU_4_IDE, ASU_5_AMM, ASU_5_CSS, ASU_5_PRC as "ASU_5_POC", the
Internship as "ASU_5_INT", the HEC requirements). 17 plan modules have no
description - the Foundation year, ASU_4_ECA, ASU_4_EDC, ASU_5_TPP,
ASU_5_EMD, ASU_5_ANE and all of Year 4 - and must get "not described".
Old modules still in the document (Digital Systems Design ASU_6_DSD, ...)
must be flagged as not in the current plan - but ASU_6_IAE, old here, is
current in Mechanical Engineering.
"""
import os
import re
import sys

import retrieve as r

failures = []

MISSING = {"ASU_S_APM", "ASU_S_ELA", "ASU_S_DST", "ASU_S_SCP", "ASU_S_LSS", "ASU_S_RIA",
           "ASU_4_ECA", "ASU_4_EDC", "ASU_5_TPP", "ASU_5_EMD", "ASU_5_ANE",
           "ASU_6_SRE", "ASU_6_IPR", "ASU_6_GGP", "ASU_6_BET", "ASU_6_COS", "ASU_6_ITE"}
EE = "BEng (Hons) Electrical and Electronic Engineering"


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.electrical_engineering_modules()
    check(len(plan) == 28, f"28 plan rows (got {len(plan)})")
    text = next(d["text"] for d in r._document_texts() if d["source"].startswith(r.EE_PREFIX + "-Study-Plan"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) CATS", text)) == 480, "CATS add up to 480")
    own = next(o for p, _, o, _ in r._programmes_without_descriptors() if p == EE)
    check(set(own) == MISSING, f"undescribed = the 17 confirmed missing modules (got {sorted(own)})")
    check({"ASU_6_DSD", "ASU_6_PRO", "ASU_5_TDP"} <= set(r.outdated_descriptions(r.EE_PREFIX)), "old modules recognised")

    print("Routing")
    check([c for p, c, _ in r.undescribed_modules("What is ASU_6_SRE about?") if p == EE] == ["ASU_6_SRE"], "SRE -> not described")
    check(not r.undescribed_modules("What is ASU_5_PRC about?"), "PRC -> described (as ASU_5_POC)")
    check(not r.outdated_modules_asked("What is ASU_6_IAE about?"), "bare ASU_6_IAE isn't 'old' (current in Mechanical)")
    check((EE, "ASU_6_IAE", "Innovation and Enterprise") in
          r.outdated_modules_asked("What is Innovation and Enterprise in BEng Electrical and Electronic Engineering?"),
          "IAE is 'old' when Electrical is named")
    check(r.re.search(r.EE_TRIGGER, "What is Introduction to Electrical and Electronic Engineering?", r.re.I) is None,
          "Mechanical's module 'Introduction to Electrical and Electronic Engineering' isn't the programme")
    check(list(r.dual_award_fee_rows("How much does BEng (Hons) Electrical and Electronic Engineering cost?")) == ["BEng (Hons)"],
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
    for question in ("What is ASU_6_SRE / Sustainable and Renewable Energy Engineering about?",
                     "What is Biomedical Electronics Technology about in BEng (Hons) Electrical and Electronic Engineering?"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(bool(NOT_DESCRIBED.search(answer)) and len(answer) < 900, f"not described: {question[:40]}... run {run + 1}")
    for question, words in (("What is ASU_5_CSS / Circuits, Signals and Systems about?", ["signal", "matlab"]),
                            ("What is ASU_5_PRC about?", ["feedback", "control"])):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(all(w in answer.lower() for w in words) and not NOT_DESCRIBED.search(answer),
                  f"real description: {question[:40]}... run {run + 1}")
    for run in range(runs):
        answer = chat.ask("What is Digital Systems Design in BEng (Hons) Electrical and Electronic Engineering?", client)[0]
        check(re.search(r"not (?:part of|in|included in|listed in)[^.]*current[^.]*study plan", answer, re.I) is not None,
              f"old module flagged as not in the current plan - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How many courses is Electrical Engineering?", client)[0]
        check(re.search(r"not (?:confirmed|definitively|clearly)|unconfirmed", answer, re.I) is not None
              and "32" in answer and "24" in answer, f"course count: not confirmed + 32 + 24 - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does BEng (Hons) Electrical and Electronic Engineering cost?", client)[0]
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
