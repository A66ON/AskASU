"""Regression check for the BEng (Hons) Mechanical Engineering programme (new curriculum).

    python check_mechanical_engineering.py          # deterministic checks only (no API calls)
    python check_mechanical_engineering.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

A PARTIAL gap: the descriptor document is the old curriculum's, but most of
its codes carried over. 10 plan modules have no description (the Foundation
year, ASU_4_SMM, ASU_4_FMT, ASU_6_IGP, ASU_6_GGP) and must get "not
described"; described ones (ASU_4_DAP, ASU_5_AMM, ...) must get their real
description; old modules still in the document (ASU_6_PRO Project, ASU_4_IME,
Mathematics 1, ...) must be flagged as not in the current plan.
"""
import os
import re
import sys

import retrieve as r

failures = []

MISSING = {"ASU_S_APM", "ASU_S_ELA", "ASU_S_DST", "ASU_S_SCP", "ASU_S_LSS", "ASU_S_RIA",
           "ASU_4_SMM", "ASU_4_FMT", "ASU_6_IGP", "ASU_6_GGP"}


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("Study plan and descriptors")
    plan = r.mechanical_engineering_modules()
    check(len(plan) == 28, f"28 plan rows (got {len(plan)})")
    text = next(d["text"] for d in r._document_texts() if d["source"].startswith("BEng-Hons-Mechanical-Engineering-Study-Plan"))
    check(sum(int(c) for c in re.findall(r"(?m)^Year \d, .* - (\d+) CATS", text)) == 480, "CATS add up to 480")
    me = next(own for p, _, own, _ in r._programmes_without_descriptors() if "Mechanical" in p)
    check(set(me) == MISSING, f"undescribed = the 10 confirmed missing modules (got {sorted(me)})")
    check(set(r.outdated_mechanical_descriptions()) >= {"ASU_6_PRO", "ASU_4_IME", "ASU_4_TAD", "ASU_S_MA1"},
          "old-curriculum modules recognised (PRO, IME, TAD, MA1)")
    check("ASU_S_ALN" not in r.outdated_mechanical_descriptions(), "ASU_S_ALN is not 'old' (it's in the plan as ASU_4_ALN)")

    print("Routing")
    check([c for _, c, _ in r.undescribed_modules("What is ASU_6_IGP about?")] == ["ASU_6_IGP"], "IGP -> not described")
    check(not r.undescribed_modules("What is ASU_4_DAP about?"), "DAP -> described")
    check(not r.undescribed_modules("What is ASU_5_EDE about?"), "EDE -> described (as ASU_5_END)")
    # ASU_6_PRO is old for the 4-year plan but CURRENT in Mechanical Bridging,
    # so a bare code isn't "old"; named with the 4-year programme it is
    check(("BEng (Hons) Mechanical Engineering", "ASU_6_PRO", "Project") in
          r.outdated_modules_asked("BEng (Hons) Mechanical Engineering - what is ASU_6_PRO?"),
          "PRO -> old module (4-year programme named)")
    check(not r.outdated_modules_asked("What is the Group Design Graduation Project in BEng (Hons) Mechanical Engineering?"),
          "'Group Design Graduation Project' doesn't count as the old 'Project'")
    check(r.asu_codes_named_by_title("What is Advanced Engineering Mathematics and Modelling about in Mechanical Engineering?")
          == {"ASU_5_AMM"}, "longest title wins (AMM, not also EMM)")
    check(any(c["source"].startswith("BEng-Hons-Mechanical-Engineering-Course-Descriptions")
              for c in r.retrieve("What is Mathematics 1 in BEng (Hons) Mechanical Engineering?")[:6]),
          "'Mathematics 1' + Mechanical finds the descriptor, not only CSC 101")
    check(list(r.dual_award_fee_rows("How much does BEng (Hons) Mechanical Engineering cost?")) == ["BEng (Hons)"],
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
    for question in ("What is ASU_S_APM about?", "What is ASU_6_IGP / Individual Graduation Project about?"):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(bool(NOT_DESCRIBED.search(answer)) and len(answer) < 900,
                  f"not described: {question[:40]}... run {run + 1}")
    for question, words in (("What is ASU_4_DAP about?", ["drawing", "design"]),
                            ("What is ASU_5_AMM about in Mechanical Engineering?", ["differential equations", "numerical"])):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            check(all(w in answer.lower() for w in words) and not NOT_DESCRIBED.search(answer),
                  f"real description: {question[:40]}... run {run + 1}")
    for run in range(runs):
        answer = chat.ask("What is ASU_4_IME about?", client)[0]  # old in every current plan
        check(re.search(r"not (?:part of|in|included in|listed in)[^.]*current[^.]*study plan", answer, re.I) is not None,
              f"old module flagged as not in the current plan - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How many courses is Mechanical Engineering?", client)[0]
        check(re.search(r"not (?:confirmed|definitively|clearly)|unconfirmed", answer, re.I) is not None
              and "32" in answer and "24" in answer, f"course count: not confirmed + 32 + 24 - run {run + 1}")
    for run in range(runs):
        answer = chat.ask("How much does BEng (Hons) Mechanical Engineering cost?", client)[0]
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
