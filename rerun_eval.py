"""Re-run the 50-question live evaluation directly against the pipeline (no Streamlit).

    python rerun_eval.py          # -> eval_rerun_results.json / .md
    python rerun_eval.py v2       # -> eval_rerun_results_v2.json / .md

Calls chat.ask() exactly as app.py does on each user message: the same Groq
client setup, `history` = the conversation's prior messages (assistant entries
carry their "sources", as in st.session_state.messages) and `current_topic`
from the previous turn. State is reset before every question (= the app's
"Clear"), except that Q40 runs in Q39's conversation (a real two-turn chat:
"its" must resolve to the programme from Q39).

Writes, in the repo root:
  eval_rerun_results.json - one object per question: number, question,
                            category, answer, seconds, error
  eval_rerun_results.md   - the same, human-readable
No grading - answers are captured as returned (declines and errors included).
"""
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

import chat

ROOT = Path(__file__).resolve().parent

QUESTIONS = [
    "What GPA do Bachelor's students need to stay above to avoid academic probation?",
    "How many credit hours must a student complete before registering for the internship or graduation project?",
    "What happens if my absences in a course go above 35%?",
    "How many working days do I have to add or drop a course in the Fall semester?",
    "What is the minimum number of credit hours required to graduate with a Bachelor's degree?",
    "How much does it cost to appeal a grade, and how long does the process take?",
    "What percentage of my tuition is refunded if I withdraw during week 2 of the semester?",
    "How much is the tuition fee per credit hour for a Bachelor's programme?",
    "What are the two specialisation tracks within the Bachelor of Computer Science?",
    "How many credit hours is the Computer Science Bridging Programme, and who is it designed for?",
    "Who is the contact for the Computer Science department?",
    "Who are the departmental contacts for the Management Information Systems programme?",
    "What is the admission cap for students with a GPA below 60% applying to the Bachelor in Accounting and Finance?",
    "What does course ACC201 cover in the Arabic-taught Bachelor in Accounting programme?",
    "What career paths are listed for graduates of the Bachelor in Accounting and Finance?",
    "What are the entry requirements for the LLB (Hons) Law programme?",
    "What are the entry requirements for the Arabic-taught Bachelor in Law programme, and are they the same as the LLB?",
    "How much does the LLB (Hons) Law programme cost?",
    "How many modules and credit hours does the LLB (Hons) Law programme have?",
    "What are the entry requirements for the Bachelor in Interior Design?",
    "What are the compulsory courses in the first year of the Bachelor in Political Science?",
    "What does a Year 4 module with no published description cover in the BA (Hons) Business Management programme, "
    "for example ASU_6_IGP?",
    "What are the entry requirements for the Business Analytics track of the Bachelor in Business Administration?",
    "What are the two specialisation tracks in the Master in Computer Science, and how many credit hours is each?",
    "What are the entry requirements for the Master in Law, and are they the same as the LLB (Hons) Law programme?",
    "Can I exit the Master in Business Analytics early with a certificate?",
    "Do the study plan and course descriptions for the Master in Human Resources Management use the same course codes?",
    "How much does the Master in International Relations cost per credit hour, and is there a scholarship?",
    "How many career paths are listed for the Master in Political Science?",
    "What are the compulsory courses for the Master of Accounting and Finance, and do the study plan and course "
    "descriptions agree?",
    "Does the Master in Commercial Law have an Applied Project option, and is it described anywhere?",
    "What TOEFL score is required for admission to the Master in Business Analytics?",
    "What is the fee per credit hour for the Master in Human Resources Management, and are there scholarships?",
    "What are the entry requirements for the PhD in Accounting?",
    "What is the fee per credit hour for the PhD in Public Law?",
    "How many courses does the BEng (Hons) Civil Engineering programme have?",
    "How much does the BEng (Hons) Civil Engineering Bridging programme cost?",
    "What are the entry requirements for the Computer Science Bridging Programme?",
    "Tell me about the Master in Business Analytics programme.",
    "What are its entry requirements?",
    "What is my current GPA?",
    "Where can I find my assignments for CSC304 on Moodle?",
    "ما هي نسبة استرداد الرسوم إذا انسحب الطالب في الأسبوع الثاني من الفصل الدراسي؟",
    "كم تبلغ الرسوم الدراسية لبرنامج LLB مع مرتبة الشرف في القانون؟",
    "ما هي متطلبات القبول في برنامج ماجستير علوم الحاسوب؟",
    "ما هي متطلبات القبول في البرنامج التأسيسي لعلوم الحاسوب (Bridging)؟",
    "ما هي الدولة المقصودة بعبارة 'خارج المملكة' في شروط القبول للبرامج التأسيسية الهندسية؟",
    "What is the grading scale at ASU Bahrain (what percentage is an A, B, C)?",
    "What is the GPA classification needed for 'Excellent-Honours'?",
    "What are the scholarship tiers for high school graduates based on their average?",
]
assert len(QUESTIONS) == 50

# The categories from the original evaluation weren't supplied with the
# question list - fill in {number: "category"} to have them recorded.
CATEGORIES = {}

# Questions that continue the previous question's conversation (all others
# start fresh, like pressing "Clear" in the app).
CONTINUES_PREVIOUS = {40}


def make_client():
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        sys.exit("GROQ_API_KEY is not set (.env)")
    return Groq(api_key=api_key)


def main():
    client = make_client()
    messages, current_topic = [], ""          # = st.session_state.messages / .current_topic
    results = []
    for number, question in enumerate(QUESTIONS, 1):
        if number not in CONTINUES_PREVIOUS:
            messages, current_topic = [], ""  # = the app's "Clear"
        history = list(messages)              # prior turns, before this question (as app.py)
        messages.append({"role": "user", "content": question})
        error, answer, sources = None, None, []
        start = time.perf_counter()
        try:
            answer, sources, topic, _debug = chat.ask(question, client, history=history,
                                                      current_topic=current_topic)
            current_topic = topic
            messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as exc:  # recorded, not raised - the run continues
            error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        seconds = round(time.perf_counter() - start, 2)
        results.append({
            "number": number,
            "question": question,
            "category": CATEGORIES.get(number),
            "answer": answer,
            "seconds": seconds,
            "error": error,
            "continues_previous_question": number in CONTINUES_PREVIOUS,
            "sources": [{"source": s, "page": p} for s, p in sources],
        })
        status = "ERROR " + error if error else f"{seconds:.2f}s"
        print(f"[{number:2}/50] {status}", flush=True)

    run_at = datetime.now().isoformat(timespec="seconds")
    suffix = f"_{sys.argv[1]}" if len(sys.argv) > 1 else ""
    (ROOT / f"eval_rerun_results{suffix}.json").write_text(
        json.dumps({"run_at": run_at, "model": chat.MODEL, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = [f"# AskASU evaluation re-run ({run_at})", "",
             f"Model: `{chat.MODEL}` - pipeline called directly (`chat.ask`), as app.py does. "
             "Each question in a fresh conversation, except Q40 (asked in Q39's conversation).", ""]
    errors = [r for r in results if r["error"]]
    lines += [f"Questions run: {len(results)}; errors: {len(errors)}"
              + (" (" + ", ".join(f"Q{r['number']}" for r in errors) + ")" if errors else ""), ""]
    for r in results:
        lines += [f"## Q{r['number']}. {r['question']}", "",
                  f"- Category: {r['category'] or '(not supplied)'}",
                  f"- Time: {r['seconds']} s" + ("  ·  asked in Q39's conversation" if r["continues_previous_question"] else ""),
                  ""]
        if r["error"]:
            lines += [f"**ERROR:** `{r['error']}`", ""]
        else:
            lines += [r["answer"], ""]
            if r["sources"]:
                lines += ["Sources: " + "; ".join(f"{s['source']} (p.{s['page']})" for s in r["sources"]), ""]
    (ROOT / f"eval_rerun_results{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote eval_rerun_results{suffix}.json and eval_rerun_results{suffix}.md - {len(errors)} error(s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
