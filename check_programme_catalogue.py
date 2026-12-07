"""Regression check: "what degrees / PhDs are available?" lists every programme (2026-12-07).

    python check_programme_catalogue.py          # deterministic checks only (no API calls)
    python check_programme_catalogue.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Found by Omar testing the live app:
  - "what degrees are available?" listed Bachelor's and Master's degrees but no PhD. The only "list the
    programmes" mechanism was a keyword rule pulling the Student Handbook's 5.1 tuition table ("Bachelor's
    / Master's Degree in ..."), which predates the PhDs and also misses newer programmes (Master in
    Business Analytics, International Relations, the CS / BA tracks, the Bridging programmes).
  - "what phds are available to take" named one or two of the four. Every PhD regex was singular
    ("\\bphd\\b"), so the plural named no programme: no PhD routing, just whichever PhD chunks scored
    into the semantic top 5.
Fix: retrieve.PHD_WORDS (plurals) in all PhD patterns; retrieve.programme_catalogue() built from the
programmes that have documents in the corpus; chat.ask() attaches it, for the level(s) asked, to
"list the programmes" questions (retrieve.ENUMERATION_QUESTION).
"""
import os
import re
import sys

import retrieve as r

failures = []
PHDS = ["PhD in Accounting", "PhD in Business Administration", "PhD in Public Law", "PhD in Private Law"]
PHD_PREFIXES = {"PHD-in-Business-Administration", "PhD-in-Accounting", "PhD-in-Public-Law", "PhD-in-Private-Law"}
Q_DEGREES = "what degrees are available?"
Q_PHDS = "what phds are available to take"
Q_FOLLOW_UP = "what about phds why didnt u mention them"
Q_PHDS_AR = "ما هي برامج الدكتوراه المتاحة؟"


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def deterministic():
    print("PhD detection (plurals)")
    for q in (Q_PHDS, "What PhDs does ASU offer?", "what doctorates are there", "Which Ph.D.s are offered?"):
        detected = r._detect_program_prefix(q)
        check(detected and set(detected[0]) == PHD_PREFIXES, f"all four PhDs routed: {q!r}")
    check(set(r._detect_program_prefix("PhD in Accounting fees")[0]) == {"PhD-in-Accounting"},
          "a named PhD still routes to itself")
    check(not r.PHD_WORDS.search("phdx") and r.PHD_WORDS.search("PhDs"), "PHD_WORDS: whole words, plurals")

    print("Programme catalogue")
    cat = r.programme_catalogue()
    check([n.split(" (")[0] for n in cat["PhD"]] == sorted(PHDS), "4 PhDs in the catalogue")
    check(len(cat["Master"]) == 9 and any("Business Analytics" in n for n in cat["Master"])
          and any("International Relations" in n for n in cat["Master"]), "9 Master's, incl. the newer ones")
    check(len(cat["Bachelor"]) == 24, "24 Bachelor's-level programmes (incl. tracks, Bridging, Dual Award)")
    labels = {r._program_label(c["source"]) for c in r.load_all_chunks()
              if not c["source"].startswith(r._GENERAL_DOCUMENT_PREFIXES)}
    check(labels <= set(r._CATALOGUE_NAMES), "every programme in the corpus has a display name "
          "(a new programme without one is still listed, by its label - add it to _CATALOGUE_NAMES)")

    print("Which questions are 'list the programmes' questions")
    for q, expected, levels in ((Q_DEGREES, True, ["Bachelor", "Master", "PhD"]), (Q_PHDS, True, ["PhD"]),
                                (Q_FOLLOW_UP, True, ["PhD"]), ("Which master's programmes are offered?", True, ["Master"]),
                                ("What is the PhD in Accounting?", False, None),
                                ("What are the entry requirements for the PhD in Accounting?", False, None),
                                ("Which electives in the MBA?", False, None)):
        ok = bool(r.ENUMERATION_QUESTION.search(q)) == expected and (levels is None or r.levels_asked(q) == levels)
        check(ok, f"{'list' if expected else 'not a list'} question{' (' + '/'.join(levels) + ')' if levels else ''}: {q!r}")


OVERVIEW = [  # (question, levels) - phrasings the first version of the pattern missed (structural review)
    ("Tell me about postgraduate study options at ASU", ["Master", "PhD"]),
    ("Show me everything ASU offers", ["Bachelor", "Master", "PhD"]),
    ("Does ASU offer doctoral degrees?", ["PhD"]),
    ("Can I do a PhD at ASU?", ["PhD"]),
    ("I want to continue my studies after my master, what options do I have?", ["PhD"]),
]
NOT_OVERVIEW = ["Can I do a master in law part time?", "Does ASU offer a scholarship?",
                "What options do I have for paying fees?", "What are my options if I fail a course?",
                "Does the Master in Commercial Law have an Applied Project option?", "What is the refund policy?"]


def structural():
    print("Structural review (2026-12-07)")
    import chat
    for q, levels in OVERVIEW:
        check(bool(r.ENUMERATION_QUESTION.search(q)) and r.levels_asked(q) == levels,
              f"overview question ({'/'.join(levels)}): {q!r}")
    for q in NOT_OVERVIEW:
        check(not r.ENUMERATION_QUESTION.search(q), f"not an overview question: {q!r}")
    prompt = chat.SYSTEM_PROMPT
    check("complete program" not in prompt.lower() and "is NOT a complete catalogue" in prompt,
          "system prompt no longer calls the Handbook tuition table the complete catalogue")
    check("PhD programmes" in prompt and "Dual Award" in prompt, "system prompt states the current scope (incl. PhDs)")
    check("For BACHELOR'S students, a summer semester has a maximum course load of 3 courses" in prompt
          and "summer \\\nmaximum of 6 credit hours" not in prompt and "maximum of 6 credit hours" in prompt.replace("\n", " "),
          "summer 3 courses / 9 credit hours scoped to Bachelor's; Master's = 6")
    check("for Computer Science students" not in prompt, "no Computer-Science-only summer wording left")
    check("Masters that no fee document lists" not in open(chat.__file__, encoding="utf-8").read(),
          "dead Master fee stopgap removed")
    check("Which <level> programmes" in chat.CONDENSE_PROMPT, "rewriter turns overview follow-ups / Arabic into a list question")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")
    all_phds = lambda a: all(p.lower() in " ".join(a.split()).lower() for p in PHDS)

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = chat.ask(question, client)[0]
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", " ".join(answer.split()))

    ask(Q_DEGREES, lambda a: all_phds(a) and re.search(r"Master in Business Analytics", a)
        and re.search(r"Bachelor in Computer Science", a), "degrees: all 4 PhDs + Master's + Bachelor's")
    ask(Q_PHDS, lambda a: all_phds(a) and not re.search(r"\bonly\b[^.]{0,40}\bPhD", a, re.I), "PhDs: all four")
    ask(Q_PHDS_AR, lambda a: sum(w in a for w in ("المحاسبة", "إدارة الأعمال", "القانون العام", "القانون الخاص")) >= 4
        or all_phds(a), "PhDs (Arabic): all four")
    masters = ["Master in Business Analytics", "Master in International Relations", "Master in Law",
               "Master in Human Resources Management"]
    ask("Tell me about postgraduate study options at ASU",
        lambda a: all_phds(a) and all(m.lower() in a.lower() for m in masters)
        and not re.search(r"(?:only|offered through) (?:a |the )?Master", a, re.I),
        "postgraduate options: all 4 PhDs and the Master's (not just the Master in CS)")
    ask("Show me everything ASU offers", lambda a: all_phds(a) and "Master in Business Analytics" in a
        and "Bachelor in Computer Science" in a, "everything: all three levels")
    ask("Does ASU offer doctoral degrees?", all_phds, "doctoral degrees: all four PhDs")
    ask("What is the maximum number of credit hours in the summer semester?",
        lambda a: re.search(r"\b(?:9|nine)\b", a) and re.search(r"\b(?:6|six)\b", a),
        "summer limit, no programme named: 9 (Bachelor's) and 6 (Master's)")
    ask("How many credit hours can a Master in Law student take in summer?",
        lambda a: re.search(r"\b(?:6|six)\b", a) and not re.search(r"\b(?:9|nine) credit", a),
        "summer limit, Master's student: 6, not 9")
    # Omar's exact conversation: degrees -> "why didn't you mention PhDs" -> "what phds"
    for run in range(runs):
        history, topic, oks = [], "", []
        for q in (Q_DEGREES, Q_FOLLOW_UP, Q_PHDS):
            answer, sources, topic, _ = chat.ask(q, client, history=list(history), current_topic=topic)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer, "sources": sources}]
            oks.append(all_phds(answer))
            if not oks[-1]:
                print(f"        {q!r} answer was:", " ".join(answer.split()))
        check(all(oks), f"3-turn conversation: every turn names all 4 PhDs - run {run + 1}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    structural()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
