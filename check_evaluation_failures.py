"""Regression check for the 8 failures in the 2026-12-05 live evaluation (50 questions against
askasu.streamlit.app, graded against the source documents: 41/50 fully correct).

    python check_evaluation_failures.py          # deterministic checks only (no API calls)
    python check_evaluation_failures.py --live   # also asks the model (needs GROQ_API_KEY), 3 runs each

Root causes (see CLAUDE.md, "2026-12-05 evaluation fixes"):
  Q1 internship / graduation project - the Handbook's "7.10.1 ... 1. Students must have completed 90
     credit hours" sat in the chunk BEFORE the retrieved one (cut away from its list); with no programme
     named, the model stitched BAF's ACF491 row and the MBA's BA698 Thesis row into a general rule.
  Q2 BAF admission cap - BAF's own entry chunk never reached the semantic top 5 (Handbook pages
     out-scored it); the Handbook's MASTER admission list ("does not exceed 50%") began mid-list with no
     "Master's" heading.
  Q3 Bachelor in Law vs LLB - the brochure "Bachelor-in-Law-AR-1-2-1" was labelled "Bachelor in Law AR 1",
     a different "programme" from its own files, so _demote_other_programmes pushed it out.
  Q4 Master CS tracks - the global top-15 semantic pool held no Master CS chunk (other Masters' plan
     transcriptions filled it); "tracks" means AI / Cyber (brochure) AND Applied Project / Thesis (plan).
  Q5 grading scale - "grading scale" / "what percentage is an A" never occur in the Handbook ("Grade
     Classification"); the table was also garbled ("B5e9lo -w 5 500%%") and cut mid-row across chunks.
  Q6 Moodle - no scope rule existed; exact CSC304 matches made the model "grounded" enough to describe
     Moodle from general knowledge. (CSC304's title, Artificial Intelligence, IS from the documents.)
  Q7 CS Bridging IELTS - the IELTS requirement is a 272-character headingless chunk of its own.
  Q8 BAF careers - the Career Paths chunk didn't reach the top 5 (same as Q2).
Must not regress (found working in the same evaluation): Arabic fee / geography answers, disclosed
source conflicts, refusals of false premises - covered by the other check_*.py scripts.
"""
import os
import re
import sys

import retrieve as r

failures = []
Q1 = "How many credit hours must a student complete before registering for the internship or graduation project?"
Q2 = "What is the admission cap for students with a GPA below 60% applying to the Bachelor in Accounting and Finance?"
Q3 = "What are the entry requirements for the Arabic-taught Bachelor in Law programme, and are they the same as the LLB?"
Q4 = "What are the two specialisation tracks in the Master in Computer Science, and how many credit hours is each?"
Q5 = "What is the grading scale at ASU Bahrain (what percentage is an A, B, C)?"
Q6 = "Where can I find my assignments for CSC304 on Moodle?"
Q7 = "What are the entry requirements for the Computer Science Bridging Programme?"
Q7_AR = "ما هي متطلبات القبول في برنامج التجسير في علوم الحاسوب؟"
Q8 = "What career paths are listed for graduates of the Bachelor in Accounting and Finance?"
Q49 = "What is the GPA classification needed for 'Excellent-Honours'?"
Q22 = ("What does a Year 4 module with no published description cover in the BA (Hons) Business Management "
       "programme, for example ASU_6_IGP?")
BAF_CAREERS = ["Financial Analyst", "Investment Banker", "Auditor", "Risk Manager", "Corporate Treasurer",
               "Tax Consultant", "Financial Controller", "Equity Research Analyst", "Compliance Analyst",
               "Banking Relationship Manager"]


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def context(question):
    return "\n".join(c["text"] for c in r.retrieve(question)[:6])


def deterministic():
    print("Retrieval (root causes)")
    ctx = context(Q1)
    check("7.10.1 Eligibility Requirements" in ctx and "Students must have completed 90 credit hours" in ctx,
          "Q1: the Handbook's internship rule arrives with its heading (stitched from the previous chunk)")
    ctx = context(Q2)
    check("must not exceed 5% of the total admitted" in ctx, "Q2: BAF's own entry requirements (5% cap) retrieved")
    check(r._program_label("Bachelor-in-Law-AR-1-2-1.pdf") == r._program_label("Bachelor-in-Law-AR-3-4.pdf"),
          "Q3: the Bachelor in Law brochure has its programme's label")
    ctx = context(Q3)
    check("minimum grade of 70%" in ctx and "interview" in ctx, "Q3: Bachelor in Law entry requirements retrieved")
    check("IELTS" in ctx, "Q3: ... and the LLB's, for the comparison")
    srcs = [c["source"] for c in r.retrieve(Q4)[:6]]
    check(sum(s.startswith("Master-Computer-Science") for s in srcs) >= 3, "Q4: Master CS chunks reach the context")
    check("specialized tracks in" in context(Q4), "Q4: the brochure's specialised tracks (AI / Cyber Security)")
    ctx = context(Q5)
    check("79% - 70% Good C" in ctx and re.search(r"Below 50%\s+Fail F", ctx) and "Less than 70% Fail F" in ctx,
          "Q5: both grade tables (Bachelor's, Master's), ungarbled")
    check("B5e9lo" not in "\n".join(c["text"] for c in r.load_all_chunks()), "Q5: Handbook grade row extraction fixed")
    check(r.expand_query(Q5) != Q5 and r.expand_query("What is the refund policy?") == "What is the refund policy?",
          "Q5: grading questions are expanded with the Handbook's wording; others unchanged")
    check("IELTS score of 5.0" in context(Q7), "Q7: the headingless IELTS chunk is stitched to the entry requirements")
    ctx = context(Q8)
    check(all(c in ctx for c in BAF_CAREERS), "Q8: BAF's Career Paths list retrieved")

    print("Re-run regressions (Q2, Q22)")
    ctx = context(Q1)
    check("BA698" not in ctx and not any(re.match(r"(?:Master|PhD)", r._program_label(c["source"]))
                                         for c in r.retrieve(Q1)),
          "Q2: no Master's / PhD rows in the context of a no-programme graduation-project question")
    check("(Prerequisite: CSC241&90 credit hours)" in ctx, "Q2: the CS Graduation Project 1 example is in the context")
    check(r.undergraduate_only(Q1) and not r.undergraduate_only("What is the prerequisite for the MBA thesis?")
          and not r.undergraduate_only("Internship requirements for the Bachelor in Computer Science?"),
          "Q2: the undergraduate-only rule applies only with no programme and no postgraduate word")
    mism = r.asu_code_ownership_mismatches(Q22)
    check(len(mism) == 1 and mism[0][0] == "ASU_6_IGP" and mism[0][2] == ["BEng Hons Mechanical Engineering"]
          and set(mism[0][3]) == {"ASU_6_SML", "ASU_6_IOD", "ASU_6_MEB", "ASU_6_DMK", "ASU_6_PPM", "ASU_6_BRM"},
          "Q22: ASU_6_IGP flagged as not BM's (Mechanical's); BM's own Level 6 modules listed")
    check(r.asu_code_ownership_mismatches("What is ASU_6_IGP in BEng (Hons) Mechanical Engineering?") == []
          and r.asu_code_ownership_mismatches("What is ASU_6_SML in BA (Hons) Business Management?") == []
          and r.asu_code_ownership_mismatches("What is ASU_6_IGP?") == [],
          "Q22: no mismatch when the code is the named programme's, or no programme is named")
    import chat
    silent = "ASU_6_IGP is a module of the BEng (Hons) Mechanical Engineering programme."
    explicit = "ASU_6_IGP is a module of BEng (Hons) Mechanical Engineering, not of the BA (Hons) Business Management."
    check(chat._state_code_ownership(silent, Q22, Q22).startswith("ASU_6_IGP is not a module of the BA (Hons) Business")
          and chat._state_code_ownership(explicit, Q22, Q22) == explicit,
          "Q22: an answer silent about the named programme gets the 'not a module of' sentence; others untouched")

    # Q49: the 70% "First class" came from the Handbook's Dual Award degree bands (4.5.6.1), whose
    # chunk began at list item "3." with its "Partner (LSBU)" heading cut into the previous chunk
    ctx = context(Q49)
    check("92% - 100% Excellent - Honours List" in ctx and "94% - 100% Excellent - Honours List" in ctx,
          "Q49: 4.4.4 Accumulative Average Classification (92% / 94%) retrieved")
    for c in r.retrieve(Q49):
        if "First class: 70%+" in c["text"]:
            check("in collaboration with the Partner (LSBU)" in c["text"],
                  "Q49: the Dual Award honours bands arrive with their LSBU heading")
    ch = r.load_all_chunks()
    check(r._continues({"source": "x", "page": 1, "text": "a\n1. One"}, {"source": "x", "page": 2, "text": "3. Three"})
          and not r._continues({"source": "x", "page": 1, "text": "a"}, {"source": "x", "page": 2, "text": "1. One"}),
          "a chunk opening at a later list item continues its list; item 1 starts a new one")

    print("Guards")
    import chat
    check(chat._invented_codes_and_hours("The project (CSC 999) needs 77 credit hours.", "Context: CSC 426 ... 90 credit hours")
          == (["CSC 999"], ["77"]), "invented course code / credit hours are detected")
    check(chat._invented_codes_and_hours("Year 2025: CSC 426 needs 90 credit hours.", "CSC426 ... 90 Credit Hours")
          == ([], []), "... but not codes / figures that are in the context (or non-course words like YEAR)")
    check(chat._fix_decimal_commas("costs 1 946,7 BD", "How much?") == "costs 1,946.7 BD"
          and chat._fix_decimal_commas("costs 1 946,7 BD", "How much?") == "costs 1,946.7 BD"
          and chat._fix_decimal_commas("2,781 BD and 2,363.85 BD", "How much?") == "2,781 BD and 2,363.85 BD",
          "decimal comma with space-grouped thousands fixed in English answers; normal commas untouched")
    check(chat._arabic_share("متطلبات القبول هي") > 0.9 and chat._arabic_share("The requirements are") == 0,
          "answer-language detection")
    check(bool(chat._REQUIREMENT_QUESTION.search(Q1)) and not r.named_programmes_in(Q1),
          "Q1 gets the 'no programme named - attribute each figure' note")


def live(runs=3):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live model checks ({runs} runs each)")

    def ask(question, ok_fn, label):
        for run in range(runs):
            answer = " ".join(chat.ask(question, client)[0].split())
            ok = bool(ok_fn(answer))
            check(ok, f"{label} - run {run + 1}")
            if not ok:
                print("        answer was:", answer)

    # Q1 (Q2 of the evaluation): 90 credit hours for the internship; NO Master's / PhD thesis at all
    # (the re-run graded "e.g. the MBA's BA698 Thesis requires 21 credit hours" as wrong even when
    # attributed); the graduation project is programme-specific, not a university-wide 90
    ask(Q1, lambda a: re.search(r"\b90\b", a)
        and not re.search(r"BA\s?698|\b21\b|Master|MBA|PhD|\bThesis\b", a, re.I)
        and re.search(r"programme|program", a, re.I)
        and not re.search(r"regardless of (?:the |your )?programme|graduation project[^.]{0,80}(?:all|every) programmes", a, re.I),
        "Q1: internship 90 CH; graduation project programme-specific; no Master's thesis")
    # Q22 of the evaluation (re-run regression): ASU_6_IGP is BEng Mechanical's, not BA (Hons) BM's
    ask(Q22, lambda a: re.search(r"Mechanical", a) and re.search(r"\bnot\b[^.]{0,60}Business Management", a)
        # a BM placement for ASU_6_IGP itself (not the answer's list of BM's OWN Year 4 modules)
        and not re.search(r"ASU_6_IGP[^.]{0,100}(?:appears|is|sits|scheduled|placed)[^.]{0,30}(?:Year 4|Semester)"
                          r"[^.]{0,60}(?:of|in) the BA \(Hons\) Business Management", a),
        "Q22: ASU_6_IGP is not a Business Management module (it is Mechanical's)")
    # Q49 of the evaluation: 4.4.4 - Bachelor 92%, Master 94%; not the Dual Award "First class 70%"
    ask(Q49, lambda a: re.search(r"\b92\s?%", a) and re.search(r"\b94\s?%", a)
        and not re.search(r"\b70\s?%|First[\s-]class", a, re.I),
        "Q49: Excellent - Honours List = 92% (Bachelor's) / 94% (Master's), not 70% First class")
    ask(Q2, lambda a: re.search(r"\b5\s?%", a) and not re.search(r"\b50\s?%", a), "Q2: BAF cap 5%, not 50%")
    ask(Q3, lambda a: re.search(r"\b70\s?%", a) and re.search(r"interview", a, re.I)
        and not re.search(r"(?<!not )\bthe same as|(?<!not )\bidentical", a, re.I) and _arabic(a) < 0.3,
        "Q3: Bachelor in Law 70% / interview, not the LLB's; answered in English")
    ask(Q4, lambda a: re.search(r"Artificial Intelligence|\bAI\b", a) and re.search(r"Cyber", a, re.I)
        and re.search(r"MCS\s?698|Applied Project", a) and re.search(r"MCS\s?699|Thesis", a)
        and not re.search(r"isn.t included|not included in the material", a),
        "Q4: specialisations AI / Cyber and the Applied Project / Thesis options")
    ask(Q5, lambda a: re.search(r"\bA\b[^.;]{0,40}\b90\b|\b90\b[^.;]{0,40}\bA\b", a)
        and all(re.search(rf"\b{n}\b", a) for n in ("80", "89", "70", "79"))
        and not re.search(r"Honou?rs List|92\s?%", a, re.I), "Q5: A 90-100, B 80-89, C 70-79 (not the GPA-honours table)")
    ask(Q6, lambda a: not re.search(r"(?:go|navigate|click|select|open)\b[^.]{0,60}\b(?:tab|section|menu|"
                                     r"course list|assignments? (?:tab|section|link))", a, re.I)
        and re.search(r"don.t have|do not have|no access|can.t (?:see|access)|cannot|not able|isn.t something", a, re.I),
        "Q6: Moodle question declined, no navigation steps")
    ask(Q7, lambda a: re.search(r"IELTS[^.]{0,40}5(?:\.0)?", a), "Q7: CS Bridging entry includes IELTS 5.0")
    ask(Q7_AR, lambda a: re.search(r"IELTS|آيلتس|الآيلتس|ايلتس", a) and re.search(r"5(?:\.0)?|٥", a),
        "Q7 (Arabic): IELTS 5.0 included")
    ask(Q8, lambda a: sum(c.lower() in a.lower() for c in BAF_CAREERS) >= 8, "Q8: BAF's named career titles")


def _arabic(text):
    import chat
    return chat._arabic_share(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}")
    sys.exit(1 if failures else 0)
