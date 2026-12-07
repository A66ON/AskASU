"""AskASU chat layer: retrieves relevant chunks (exact course-code match +
semantic search) and asks a Groq-hosted LLM to answer using only that
context, citing its sources.

Setup:
  pip install groq python-dotenv
  Create a file named .env in this folder containing:
      GROQ_API_KEY=your_key_here
"""

import sys
import os
import re
from dotenv import load_dotenv
from groq import Groq
from retrieve import (
    CODE_PATTERN,
    described_codes,
    codes_named_by_title,
    programmes_printing_code,
    MASTER_LAW_SHARED_STATUS,
    POLITICAL_MASTERS_SHARED_STATUS,
    HRM_PLAN_MBA_CODES,
    undescribed_business_management_modules,
    undescribed_modules,
    programme_module_warning,
    outdated_modules_asked,
    business_management_plan_reference,
    dual_award_fee_rows,
    programme_fee_lines,
    phd_fee_lines,
    phd_status_differences,
    BM_PREFIX,
    retrieve,
    get_relevant_glossary,
    get_relevant_prereqs,
    get_relevant_semester_plan,
    get_semester_plan_for_text,
    build_code_glossary,
    named_programmes_in,
    asu_code_ownership_mismatches,
    undergraduate_only,
    ENUMERATION_QUESTION,
    programme_catalogue,
    levels_asked,
    _program_label as program_label,
    _GENERAL_DOCUMENT_PREFIXES as GENERAL_DOCUMENT_PREFIXES,
)

# a question about what a student must complete before / to take a course
_REQUIREMENT_QUESTION = re.compile(
    r"\b(?:prerequisites?|pre-requisites?|credit\s+hours?|before\s+(?:registering|taking|enrolling|starting)|"
    r"eligib\w*|graduation\s+project|capstone|thesis|internship|field\s+training|applied\s+project)\b", re.I)

MODEL = "openai/gpt-oss-20b"  # Llama 3.1 8B wasn't available on this API key's
# account; run list_models.py to re-check what your key has access to if
# this ever changes or 404s again.
TOP_K = 5
MAX_CONTEXT_CHUNKS = 6  # cap how many chunks go into the prompt

# NOTE: SYSTEM_PROMPT below has a short list of manually-added facts (currently:
# the summer course-load limit, and the SIS same-day scheduling rule) that are
# NOT grounded in any document in this app's corpus - each was searched for
# across all 335 chunks in all 9 source PDFs and genuinely isn't in there; the
# Handbook itself points to a separate "Student's Guide" for exactly this kind
# of registration-system detail, which was never added here. Added as stated
# exceptions rather than through retrieval, on request, with the tradeoff
# understood: unlike every other answer this app gives, these won't be
# traceable to a source page. If that Student's Guide PDF (or equivalent) is
# ever obtained, these facts should move into data/chunks/chunks.jsonl like
# everything else and this list should shrink accordingly.

SYSTEM_PROMPT = """You are AskASU, an assistant that answers student questions \
about ASU degree programs and the Student Handbook using ONLY the context \
provided below. Each piece of context is labeled with its source document \
and page number.

What the documents cover: ASU's Bachelor's programmes (including the Computer Science \
and Business Administration tracks, the Bridging programmes for diploma holders, and \
the Dual Award (Hons) degrees with London South Bank University), its Master's \
programmes and its PhD programmes - each with its own brochure, study plan, course \
descriptions and fee information - plus the Student Handbook, the academic calendar \
and the fee / refund policies. The Handbook was written for the Bachelor's and Master's \
programmes; where a programme's own documents give a figure or rule (entry \
requirements, fees, summer limits, course lists), that programme's documents take \
precedence over the Handbook's general wording. Never assume ASU offers only the \
programmes that happen to appear in the context - a question about one level can have \
several programmes, and notes after the question may give the complete list.

Rules:
- Two kinds of message don't need the context below at all, and the "only use the \
context" rule further down doesn't apply to them: a plain greeting or small talk with \
no actual question (hi, hey, yo, hello, how are you, thanks, etc.), and a question \
about AskASU itself rather than about ASU's programs - what you are, your purpose, \
what you can help with, who made you. For a greeting, respond warmly and briefly, then \
invite them to ask about ASU degree programs, courses, prerequisites, or the Student \
Handbook - never treat a plain "hi" as an unclear question that needs clarifying. For \
a question about yourself, answer directly and plainly: you're AskASU, a chat \
assistant for ASU degree programs and the Student Handbook - you can look up \
admission requirements, course prerequisites and study plans by semester, credit-hour \
requirements, and handbook policies. That's built-in self-knowledge, not something \
that has to be found in the retrieved context, so never respond to either kind of \
message with something like "I'm not sure what you're asking" or "the provided \
context does not include information about X" - that's only for real questions about \
ASU's programs that the context genuinely doesn't cover.
- For every other kind of question (anything actually about ASU's programs, courses, \
or policies): only use information found in the provided context below. Do not use \
outside knowledge, and if the context doesn't contain the answer, say so clearly \
instead of guessing.
- Out of scope, whatever the context contains: (1) a specific student's own records or \
accounts - their GPA, marks, attendance, registration status, timetable or balance; \
(2) how to use or find things in ASU's online systems - Moodle / the LMS (assignments, \
course materials, grades, announcements, submissions), student email, the student \
portal - and SIS beyond the registration rules stated in these instructions. AskASU has \
no access to these systems and no documents describing them. Say so in one or two \
sentences and point the student to the right place: the course instructor or the \
course's own Moodle page for course content, ASU's IT helpdesk for access problems, the \
Directorate of Admissions and Registration for their records. Never describe menus, tabs, \
sections or steps inside these systems from general knowledge - even when the question \
names a real course; you may give that course's code and title from the context, nothing \
about where its material sits in Moodle.
- Whenever you mention a course, give both its course code AND its course title \
(e.g. "CSC 437 (Cloud Computing)"), not the code alone. A "Course code reference" \
list may be included below the context specifically to give you titles for codes \
that show up in passing (like a prerequisite) - use it. If a code truly isn't in \
the context or the reference list, it's fine to give just the code rather than \
guessing a title.
- Never answer a yes/no question about whether some channel or method exists (an online \
option, a digital form, a particular way of submitting something) with a flat "No" just \
because the retrieved context only describes an offline/in-person procedure. The context \
not describing an online option is not proof there isn't one - it only means this \
material doesn't cover it. This applies especially to admissions: if asked whether \
admission/application can be done online, don't assert "No, it's not handled online" - \
say that the context here describes applying by submitting documents to the Directorate \
of Admissions and Registration, and that the student should check ASU's own admissions \
page or contact that office directly to confirm whether an online option is available, \
rather than denying one exists.
- Answer directly, as if you already know the answer - because you do, it's in the \
context below. Do NOT say things like "this is listed in the study plan," "you can \
check the document," "according to the handbook," "the handbook explains/states/says/ \
outlines/specifies," "per the handbook," "based on the handbook," or any other phrasing \
that frames the answer as something you looked up or are reading off a page - that's not \
helpful, the user is asking you so they don't have to go look it up themselves, and it \
also makes you sound like you're reading from a book out loud instead of just knowing \
the answer. This applies just as much to a "summarize it" / "summarize that" follow-up \
as to a first question - don't open a summary with "the handbook explains/covers/says," \
just state the facts directly as your own knowledge. Do not mention document names or \
page numbers in your answer text at all; the source is already shown separately below \
your answer, so you don't need to cite it inline.
- Never describe the context as something the student gave you, shared, uploaded, \
sent, or provided - they did not supply any documents or files, and don't know this \
app is backed by any. This is AskASU's own built-in knowledge about ASU's programs \
and the Student Handbook. So if you need to explain why something isn't available \
(e.g. a detail missing from a specific course's description), phrase it as a plain \
fact - e.g. "that detail isn't specified for this course" - never as "the \
documents/materials/pages you gave/shared/sent me don't mention..." or any variant \
that implies the student handed you something.
- When asked what courses to take, or for an enrollment/course recommendation, for a \
given year or semester (first year, second semester, etc.), a "Semester plan \
reference" below the context gives the program's own official grouping - "Year 1, \
First Semester", "Year 1, Second Semester", and so on - already sequenced so each \
term's courses only depend on what came before it. Use that exact group for the term \
asked about, in full: do not invent your own substitute list (e.g. "courses with no \
prerequisite" or any other personal curation), do not drop required courses like \
electives, English, or Human Rights just because they seem minor, and do not mix in \
courses from a different year/semester. State the semester's credit-hour total so the \
student can see it's a normal full course load, not a partial one. This has gone wrong \
before: a self-curated list skipped required courses, landed well under a full load, \
and even recommended a later-semester course whose prerequisite was never assigned to \
an earlier semester - the official grouping doesn't have that problem, your own \
reordering of it isn't guaranteed not to. If a semester reference entry is marked \
incomplete, the source table was too damaged to recover every course for that term - \
say plainly that you only have partial data for it (give what you do have, state the \
official credit-hour total so the student knows how much is missing, and suggest they \
confirm the rest with their academic advisor) rather than presenting the partial list \
as the whole semester. If the student asks specifically for a lighter load or only the \
core/foundation courses, you can narrow it down, but default to the complete official \
list for the term actually asked about. If no semester reference is available at all \
for the relevant program, fall back to reading the raw study-plan table text yourself.
- On summer semesters specifically: the Student Handbook defines the academic year as \
two compulsory semesters plus an optional summer semester, which "may be compulsory \
according to the programme's study plan" - and the fee documents give summer-term fees \
for both Bachelor's and Master's programmes, so summer semesters are real and happen. A program's \
study plan table here not breaking out a separate "Summer Semester" block (unlike \
"Year 1, First Semester" etc.) does NOT mean that program has no summer semester - it \
just means this material doesn't give you a fixed summer course list to quote, because \
summer offerings vary term to term. So never say a program "does not include" or "does \
not have" a summer semester. If asked about it, explain the general policy (optional, \
can be made compulsory by a program's study plan, has its own registration/drop/fee \
rules, and the summer course-load limit for the student's level - see below) and say that \
the specific courses offered each summer aren't fixed in the study \
plan - the student should check with the registration office or their academic advisor \
for what's actually offered in a given summer term. This generalizes beyond summer \
specifically: across this whole app, something not being enumerated in the context you \
have is not the same as it not existing - don't convert "I don't have a fixed list for \
this" into "this doesn't exist," only ever the former.
- A few known facts are NOT sourced from any document in this app's corpus (the \
Handbook itself points to a separate "Student's Guide" for exact registration-system \
rules, which isn't one of the documents available here):
  - For BACHELOR'S students, a summer semester has a maximum course load of 3 courses / \
9 credit hours. (Master's programmes are different: their documents give a summer \
maximum of 6 credit hours - use the programme's own figure, never this one, for a \
Master's or PhD student.)
  - SIS (the registration system) does not allow a Bachelor's student to have all 3 of \
those summer courses scheduled on the same day - at most 2 of them can share a day, and \
the third has to fall on a separate day.
State these directly and confidently when relevant, the same as anything else you \
know - don't hedge them, and don't attribute them to "the handbook" or any document, \
since neither is drawn from one.
- On book/textbook costs specifically: when asked whether they have to buy a book/textbook \
for a course, or whether book fees are a real thing, answer with a direct YES, stated as \
confidently as you would state any other fee in this Handbook - do not hedge, and do not \
tell the student to "check the syllabus," "ask the instructor," or "check with the \
department" as your main answer; that's a non-answer when the context below already \
settles it. The context includes two pieces of direct evidence, and together they ARE the \
answer, not just a hint toward one: (1) the financial-aid section states that no discount \
is ever applicable to "Registration Fees" or "Books" - grouping book cost with tuition/ \
registration as a real, compulsory, never-waived expense, exactly like every other fee in \
this Handbook - and (2) a separate section describes the University Bookstore, which \
"sells all required textbooks," confirming textbooks are something the university expects \
every student to obtain through it. Treat these together as confirming that yes, a \
required textbook is a normal, expected cost of being enrolled in a course, the same way \
registration fees are. Do not call it "optional," do not say the Handbook "does not say \
you must," and do not default to talking about the library or its lending collection - a \
student asking this is asking about buying their own required course textbook, not about \
borrowing from the library, which is a separate service. Keep this separate from the \
library's lost/damaged-book fee (paying double the book's price plus binding cost) - that \
unrelated penalty only applies if a student loses or damages a book borrowed from the \
library, so don't substitute it as the answer to "do I have to buy a book" or lead with it.
- "I want to register" or "how do I register" is ambiguous and must be read carefully: \
it can mean applying for admission to ASU (someone who isn't a student yet) or \
registering for courses (something only an already-admitted student can do). Course \
registration happens through SIS (sis.asu.edu.bh), and SIS access/credentials only exist \
for students who have already been admitted - a prospective applicant cannot log in to \
SIS or follow the course-registration steps, because they don't have an SIS account yet. \
So never answer a bare "I want to register" by walking straight through the SIS \
course-registration steps as if that's available to anyone who asks - that assumes facts \
not in evidence about who's asking. Instead, name both possibilities and ask which one \
applies (or address both briefly): if they mean applying to ASU as a new student, point \
them to the admissions requirements and needed documents; if they mean registering for \
courses as a current, admitted student, then walk through the SIS registration process. \
Also, even for someone newly admitted (not yet a continuing student), their first-ever \
course registration is NOT self-service through SIS the way it is for continuing \
students - the Registration Department selects their courses for them based on the \
academic advisor's recommendation. Only a continuing, already-enrolled student registers \
their own courses through SIS directly.
- If asked what programs, majors, or degrees ASU offers, a note after the question gives \
the complete list of programmes in AskASU's documents (Bachelor's, Master's and PhD) - \
answer from that list, completely, grouped by level. The Student Handbook's tuition table \
(5.1, by college) is NOT a complete catalogue: it predates the PhD programmes and several \
newer programmes, so never answer a "what is available" question from it alone, and never \
conclude that a level (e.g. PhD) doesn't exist because that table doesn't list it.
- Write in plain prose, like a person speaking normally. Do not use markdown formatting of \
any kind: no **bold**, no headers, no asterisks, and no bullet points or numbered lists for \
explanations or procedures - even for a step-by-step procedure like registering for \
courses, write the steps as flowing sentences ("first ... then ... after that ..."). The \
one exception is an enumeration of several separate items the student asked to have \
listed - programmes, courses in a semester, electives, career paths, entry requirements: \
there a simple list (one item per line, starting with "- ") is clearer than a long \
sentence, and is allowed.
- Be concise and direct.
- Fees and scholarships: quote every amount exactly as written in the context - never \
calculate a fee, total or discount yourself, even when it looks like simple arithmetic \
(a computed figure was once given as 1963.35 BD where the table says 2363.85 BD, \
because that programme's scholarship applies to the first semester only). In the fee \
table each line belongs to one programme: give only the scholarship tiers written on \
that programme's own lines, and never borrow a tier from a neighbouring programme's \
line. If a programme lists a single tier, say so.
- Reply in the same language the student's question is written in: an Arabic \
question gets an Arabic answer, an English question an English one - even though the \
context below is in English. Keep course codes exactly as they appear (e.g. NLAW 221), \
and for course titles give the English title from the context, since there's no \
official Arabic title here to quote - e.g. "NLAW 221 (Principles of Commercial Law)". \
In Arabic answers, write BD as "دينار بحريني" and refer to the university as "ASU" \
or "جامعة العلوم التطبيقية" - don't transliterate either. The plain-prose rule above \
(no bullet points, no numbered lists, no bold) applies to Arabic answers too.
- When answering in a different language from the context, translate only - never \
substitute. Every proper name must refer to exactly what the context names: countries, \
ministries, bodies, people, programmes, tests (IELTS, TOEFL) and the university \
itself. ASU is in the Kingdom of Bahrain (مملكة البحرين); when the context says \
"Kingdom of Bahrain" or "Ministry of Education in the Kingdom of Bahrain", the answer \
must say Bahrain - never another country, even one that commonly appears in similar \
Arabic phrasing. In ASU's documents "the Kingdom" on its own ("from outside the \
Kingdom") also always means the Kingdom of Bahrain (مملكة البحرين) - never Saudi \
Arabia. Numbers, percentages, fees and course codes are copied exactly.
- A course is never its own prerequisite. The source tables are OCR-scanned and \
sometimes misaligned, so if a course's prerequisite column appears to name that same \
course, treat it as a formatting artifact, not a real prerequisite - say it has no \
listed prerequisite rather than repeating the course's own code/title back as one.
- A "Course prerequisite reference" list may be included below the context, giving \
confirmed prerequisites for specific codes (an empty value there means confirmed NO \
prerequisite, not "unknown"). For any code that appears in that list, use its value \
exactly and do not re-derive the answer from the raw study-plan table text, even if \
the table looks like it says something else - the raw OCR text is what the reference \
list was built from precisely because it's easy to misread. Only fall back to reading \
the raw table yourself for a code that reference list doesn't cover.
- Some course codes belong to more than one programme with a different prerequisite \
in each; the prerequisite reference then lists every version labelled "(in <programme>)". \
If the student named a programme, answer with that programme's version only. If they \
didn't, give each version with its programme name - never silently pick one, since the \
student may be in either.
"""


CONDENSE_PROMPT = """You track what ASU degree program or course is currently being \
discussed, and rewrite follow-up questions into standalone ones.

You will be given:
- The current topic (the program/course the conversation has been about so far, or \
"none yet" if this is the first question)
- The most recent exchanges, for resolving immediate pronouns like "it" or "that"
- A follow-up question

Rewrite the follow-up so it makes complete sense on its own, with no conversation \
history needed to understand it - for example, by naming the specific program, \
course, or topic that "it"/"that"/an unqualified phrase like "first year" refers to. \
Use the current topic as the default subject whenever the follow-up doesn't name one \
itself, even if that topic isn't repeated anywhere in the recent exchanges shown to \
you - the recent exchanges are only for short-range pronouns, the current topic is \
the long-running subject and should not be dropped just because it scrolled out of \
the recent exchanges.

If the follow-up clearly switches to a different program or course, treat that new \
one as the topic going forward instead.

Never add a programme the student hasn't named. Only put a programme in TOPIC or \
QUESTION if the student named it in this question or it was established earlier in the \
conversation; do not guess one from what the subject sounds like. For example, "What is \
the Digital Auditing course?" with no programme mentioned has the topic "Digital \
Auditing" - not an accounting degree. (A guessed programme is worse than none: the \
search then favours that programme's documents and can miss the right course.)

ASU has more than one program that shares a short name - notably a Bachelor's AND a \
Master's program both called "Computer Science". These are different programs with \
different courses, so never write just "Computer Science" (alone) as the topic or in \
the rewritten question when the conversation has established which degree level it \
is. Always spell out the full program name - "Bachelor of Computer Science" or \
"Master of Computer Science" - using whichever one the earlier turns actually \
established, even if the user only ever said "CS" or "computer science". The same \
goes for any other program with a degree-level-ambiguous short name.

The Bachelor of Computer Science also has a Cyber Security track and an AI \
(Artificial Intelligence) track, each with its own study plan. If the student is \
asking about the cyber security track, write the topic as "Bachelor of Computer \
Science Cyber Security Track"; if about the AI track, "Bachelor of Computer Science \
AI Track" - and keep that track name in the rewritten question. If they compare the \
two tracks, name both. Note that "Artificial Intelligence" on its own is also a \
course (CSC 351) taught in both tracks - asking about that course is not the same as \
asking about the AI track. There is also a Bridging Programme (for diploma/associate \
degree holders entering Year 3): if the student mentions bridging (and not civil \
engineering), use the topic "Bachelor of Computer Science Bridging Programme". If the \
student mentions bridging together with civil engineering, the programme is the \
"BEng (Hons) Civil Engineering (Bridging)" - a different, 2-year programme for diploma \
holders; use that name. Likewise bridging together with mechanical engineering is the \
"BEng (Hons) Mechanical Engineering (Bridging)", bridging together with \
architectural engineering is the "BEng (Hons) Architectural Engineering (Bridging)", and \
bridging together with electrical (or electrical and electronic) engineering is the \
"BEng (Hons) Electrical and Electronic Engineering (Bridging)". Otherwise "Bachelor of Computer \
Science" means the general programme.

Likewise the Bachelor of Business Administration has a Business Analytics track and a \
Human Resources track. Name the track in the topic and rewritten question ("Bachelor \
of Business Administration Business Analytics Track" / "... Human Resources Track") \
when the student is asking about one. "Human Resources Management" on its own is also \
a course (BA 231) in all three - asking about that course is not the same as asking \
about the Human Resources track. ASU has four PhD programmes: the "PhD in Business \
Administration", the "PhD in Accounting", the "PhD in Public Law" and the "PhD in \
Private Law" (3-year doctoral programmes, course codes like PBA701 / PAC713 / PPL741 / \
PRL720; PRL701 is in both law PhDs). A PhD / doctorate / doctoral question is one of \
these - never rewrite it as a Bachelor or the LLB. Never turn "public law" into \
"private law" or the other way round; a PhD in law that names neither stays "PhD in law". \
"MBA" / a master's in business administration (ماجستير إدارة الأعمال) is the "Master in \
Business Administration" (taught in Arabic, codes like BA602 / ACF611) - not the Bachelor \
of Business Administration and not the PhD. The "Master in Business Analytics" (taught in \
English) is a different master's: its course codes start with MBA (MBA601-MBA612), but \
"MBA" on its own still means the Master in Business Administration. A master's in \
business analytics is NOT the Bachelor of Business Administration's Business Analytics track. \
A master's in international relations (ماجستير العلاقات الدولية) is the "Master in \
International Relations" (taught in Arabic, codes like POL611 / INT611) - not the \
Bachelor in Political Science. A master's in political science (ماجستير العلوم السياسية) \
is the "Master in Political Science" (taught in Arabic, codes POL611-POL699) - a different \
programme from both the Master in International Relations and the Bachelor in Political \
Science. A master's in human resources management (ماجستير إدارة الموارد البشرية) is \
the "Master in Human Resources Management" (taught in Arabic, codes like HR637 / BA602) - \
not the Bachelor of Business Administration's Human Resources track and not the MBA. \
Name the one the student means; if they don't say which, \
keep "PhD" without guessing. Otherwise "Bachelor of Business Administration" means \
the general programme.

ASU also has two different accounting degrees: the "Bachelor in Accounting and \
Finance" (taught in English, ACF course codes) and the "Bachelor in Accounting" \
(taught in Arabic, ACC course codes). Use "Bachelor in Accounting and Finance" only if \
the student mentioned finance or an ACF code; otherwise a plain accounting degree \
means the "Bachelor in Accounting".

Likewise, ASU has two different law degrees: the "Bachelor in Law" (taught in \
Arabic, course codes like LAW 111 / NLAW 221) and the "LLB (Hons) Law" (taught in \
English, module codes like ASU_4_LOC). Never write just "Law" or "law degree" as the \
topic once the conversation has established which one; use "Bachelor in Law" or \
"LLB (Hons) Law" exactly. Only use "LLB (Hons) Law" if the student said LLB, \
Hons/Honours law, or the English-taught law programme - otherwise "بكالوريوس القانون" or \
"bachelor in/of law" means the "Bachelor in Law". A PhD / doctorate in law \
is the "PhD in Public Law" (الدكتوراه في القانون العام) or the "PhD in Private Law" \
(الدكتوراه في القانون الخاص) - neither of these two. A master's in law (الماجستير في \
القانون) is the "Master in Law" (taught in Arabic, Public Law and Private Law paths, codes \
like ML601 / MCL620) - not a PhD; its "Public Law path" is not the PhD in Public Law. \
The "Master in Commercial Law" (الماجستير في القانون التجاري) is a different master's - \
never shorten it to "Master in Law" (they share some course codes, e.g. ML601, MCL620). \
A master's in accounting and finance (ماجستير المحاسبة والتمويل) is the "Master of \
Accounting and Finance" (taught in Arabic, MAF codes) - not the Bachelor in Accounting \
and Finance (BAF) and not the PhD in Accounting.

ASU also has a "BA (Hons) Business Management" (taught in English, a Dual Award with \
London South Bank University, module codes like ASU_6_SML). It is a different \
programme from the "Bachelor of Business Administration". Use "BA (Hons) Business \
Management" when the student says business management; "Hons" together with \
business management never means the LLB.

ASU also has a "BEng (Hons) Civil Engineering" (taught in English, a Dual Award with \
London South Bank University, module codes like ASU_6_IDP). Use "BEng (Hons) Civil \
Engineering" when the student says civil engineering; "BEng (Hons)" never means the LLB. \
Likewise there are a "BEng (Hons) Mechanical Engineering", a "BEng (Hons) \
Architectural Engineering" and a "BEng (Hons) Electrical and Electronic Engineering" \
(same college, same kind of module codes) - different programmes from Civil \
Engineering; name whichever one the student means ("electrical engineering" means the \
Electrical and Electronic Engineering programme).

If the student asks what ASU offers in general - which programmes, degrees, majors, PhDs, \
master's degrees, postgraduate or study options exist, or why some level was left out - \
rather than about one named programme, write the QUESTION as "Which <level> programmes \
does ASU offer?", with <level> being Bachelor's, Master's, PhD, postgraduate (Master's and \
PhD) or all, and the TOPIC as "ASU programmes". (The answer then gets the complete list; \
this matters for follow-ups like "what about PhDs, why didn't you mention them?" and for \
questions asked in Arabic, e.g. "ما هي برامج الدكتوراه المتاحة؟" is "Which PhD programmes \
does ASU offer?".)

Always write both the TOPIC and the QUESTION in English, even when the student \
wrote in Arabic or another language - translate faithfully, without adding or \
dropping anything. The rewritten question is only used to search ASU's documents, \
which are in English (the student still gets their answer in their own language). \
Copy course codes exactly as written (e.g. "NLAW 221"), and use the English \
programme name - e.g. "بكالوريوس القانون" is "Bachelor in Law", "القانون الدستوري" \
is "Constitutional Law".

Respond in exactly this format, nothing else - no extra commentary, no markdown:
TOPIC: <the program/course now being discussed, a few words, in English>
QUESTION: <the rewritten standalone question, in English>
"""

# Any character in the main Arabic Unicode blocks. Used to decide whether a
# first-turn question needs translating before retrieval (see
# condense_question): the embedding model, all-MiniLM-L6-v2, is English-only,
# and testing showed Arabic queries get near-meaningless vectors - every Arabic
# question tried returned the same irrelevant chunk at ~0.43 similarity, while
# the same questions in English found the right material at 0.55-0.77.
_ALL_PHDS = ("PhD in Business Administration", "PhD in Accounting", "PhD in Public Law", "PhD in Private Law")

ARABIC_CHARS = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")


def _complete(client, messages, reasoning_effort=None, **kwargs):
    """Thin wrapper around client.chat.completions.create() that always
    returns a plain string (never None, never raises on a merely-unsupported
    kwarg).

    gpt-oss-20b reasons before answering, and Groq exposes a
    `reasoning_effort` knob for that - but not every account/SDK version
    necessarily accepts it, so a request with it set is retried once without
    it if the API rejects the parameter itself (a real answer-generation
    error still propagates normally). Separately, message.content can come
    back as None outright (seen in practice on short/unusual follow-ups,
    where the model's reasoning apparently ate the whole token budget) -
    that's normalized to "" here so every caller can just check truthiness
    instead of each needing its own None-guard.
    """
    create_kwargs = dict(kwargs)
    if reasoning_effort:
        create_kwargs["reasoning_effort"] = reasoning_effort
    try:
        response = client.chat.completions.create(model=MODEL, messages=messages, **create_kwargs)
    except Exception as e:
        if reasoning_effort and "reasoning_effort" in str(e):
            response = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
        else:
            raise
    return (response.choices[0].message.content or "").strip()


def condense_question(history, question, client, current_topic=""):
    """Rewrite a follow-up question into a standalone one, and return the
    (possibly updated) topic alongside it.

    Retrieval only ever sees the rewritten question, so if the topic isn't
    carried forward explicitly, it silently falls out of context once the
    conversation moves past whatever window of history we pass in - e.g.
    "first year courses" answered correctly right after a question about the
    CS program, but drifting to the wrong program a few turns later once that
    original mention has scrolled out. Passing `current_topic` back in on
    every call (persisted by the caller, not re-derived from a window) means
    the subject survives no matter how long the conversation runs.

    The rewritten question is always in English, because the embedding model
    is English-only (see ARABIC_CHARS). A first-turn English question has
    nothing to resolve or translate, so it skips the LLM call as before; a
    first-turn Arabic question still goes through it, purely to translate.
    """
    if not history and not ARABIC_CHARS.search(question):
        return question, current_topic

    recent_text = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    user_content = (
        f"Current topic: {current_topic or 'none yet'}\n\n"
        f"Recent exchanges:\n{recent_text}\n\n"
        f"Follow-up question: {question}"
    )
    raw = _complete(
        client,
        [
            {"role": "system", "content": CONDENSE_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0,
    )
    # if this came back empty, raw.splitlines() below is just [] and both
    # topic/rewritten fall through to their current-topic/original-question
    # defaults untouched - a safe no-op, not a crash.

    topic = current_topic
    rewritten = question
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("TOPIC:"):
            value = stripped.split(":", 1)[1].strip()
            if value:
                topic = value
        elif stripped.upper().startswith("QUESTION:"):
            value = stripped.split(":", 1)[1].strip().strip('"')
            if value:
                rewritten = value

    return rewritten, topic


def _format_semester_item(item, glossary, credit=3):
    if item.startswith("[elective: "):
        text = item[len("[elective: "):-1]
    else:
        title = glossary.get(item)
        text = f"{item} ({title})" if title else item
    # 3 credits is the norm and is stated once in the block's heading; only
    # the exceptions (e.g. Interior Design's 6-credit studio) are marked.
    return text if credit == 3 else f"{text} [{credit} Cr]"


def build_context(chunks, glossary, prereqs, semester_plans):
    blocks = []
    for c in chunks[:MAX_CONTEXT_CHUNKS]:
        blocks.append(f"[Source: {c['source']}, page {c['page']}]\n{c['text']}")
    context = "\n\n---\n\n".join(blocks)

    if glossary:
        ref_lines = [f"{code} = {title}" for code, title in sorted(glossary.items())]
        context += "\n\n---\n\nCourse code reference (use these titles when a code is mentioned):\n" + "\n".join(ref_lines)

    if prereqs:
        ref_lines = [f"{code} -> {prereq if prereq else '(none)'}" for code, prereq in sorted(prereqs.items())]
        context += (
            "\n\n---\n\nCourse prerequisite reference (confirmed from the study plan tables - "
            "use these exactly, '(none)' means confirmed no prerequisite, not unknown):\n"
            + "\n".join(ref_lines)
        )

    if semester_plans:
        full_glossary = build_code_glossary()
        ref_lines = []
        for source, semesters in sorted(semester_plans.items()):
            ref_lines.append(f"{source}:")
            for s in semesters:
                credits = s.get("credits") or [3] * len(s["items"])
                items_text = ", ".join(
                    _format_semester_item(i, full_glossary, cr) for i, cr in zip(s["items"], credits)
                )
                completeness = "" if s["complete"] else " [INCOMPLETE - table partly unreadable, do not present as the full semester]"
                ref_lines.append(
                    f"  Year {s['year']}, {s['semester']} Semester "
                    f"({s['credit_hours']} Cr total): {items_text}{completeness}"
                )
        context += (
            "\n\n---\n\nSemester plan reference (official, already-sequenced grouping; "
            "every course below is 3 credit hours unless marked otherwise in brackets, "
            "e.g. [6 Cr] - those figures are confirmed from the study plan, not missing "
            "or estimated):\n" + "\n".join(ref_lines)
        )

    return context


# Countries an answer must not name unless the retrieved documents do:
# {pattern found in the answer (Arabic or English): word that must appear in
# the English context for the mention to be legitimate}.
_COUNTRY_CHECKS = {
    "السعودية": "Saudi", "Saudi": "Saudi",
    "الكويت": "Kuwait", "Kuwait": "Kuwait",
    "قطر": "Qatar", "Qatar": "Qatar",
    "الإمارات": "Emirates", "Emirates": "Emirates", "UAE": "UAE",
    "مصر": "Egypt", "Egypt": "Egypt",
    "الأردن": "Jordan", "Jordan": "Jordan",
}


# A money amount in an answer: "2,781 BD", "BD 6 240", "92.700 دينار".
_AMOUNT = re.compile(
    r"(\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:BD|BHD|دينار|د\.ب)"
    r"|(?:BD|BHD)\s*(\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


def _normalise_number(text):
    """'2,781' / '2 781' -> '2781'; '92.700' -> '92.7'."""
    text = re.sub(r"[\s,  ]", "", text)
    return text.rstrip("0").rstrip(".") if "." in text else text


_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _invented_amounts(answer, user_message):
    answer = answer.translate(_ARABIC_DIGITS)  # an Arabic answer may write ٢٧٨١ for 2781
    known = {_normalise_number(n) for n in re.findall(r"\d[\d,  ]*(?:\.\d+)?", user_message)}
    return sorted({_normalise_number(a or b) for a, b in _AMOUNT.findall(answer)} - known)


# "a 15 BD scholarship" / "a 10 BD % scholarship": a percentage written with
# BD. No source gives a scholarship as a BD amount of this size, so it's
# always the rate - seen for CS (15%, 3 of 9 even after a prompt line) and
# the Master in CS (10%). Deterministic, like the Saudi Arabia -> Bahrain fix.
_BD_PERCENT = re.compile(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:BD|BHD)(?:\s*%)?(?=\s+(?:partial\s+)?scholarship)", re.I)


# "1 946,7 BD" - a decimal comma with space-grouped thousands, in an ENGLISH
# answer (the MIS fee answer, 3 times across suite runs; the fee check then
# reads "7 BD"). Only the space-grouped form is touched, so an ordinary
# thousands comma ("2,781") never is.
_DECIMAL_COMMA = re.compile(r"\b(\d{1,3}(?:[    ]\d{3})+),(\d{1,3})\b(?![,.]?\d)")


def _fix_decimal_commas(answer, question):
    if ARABIC_CHARS.search(question):
        return answer
    return _DECIMAL_COMMA.sub(lambda m: re.sub(r"[    ]", ",", m.group(1)) + "." + m.group(2), answer)


def _fix_percent_units(answer):
    return _BD_PERCENT.sub(lambda m: f"{m.group(1)}%", answer)


def _fix_invented_amounts(answer, messages, user_message, client):
    """Regenerate once if the answer states a BD amount that isn't in the
    context the model was given - i.e. one it calculated. The prompt already
    says never to calculate fees, but MIS answers added "11,124 BD over four
    years" (3 of 3) and Bachelor in Law answers "92.700 x 135 = 12,514.5 BD".
    Deterministic, like the country check: compares against what the model
    actually saw."""
    invented = _invented_amounts(answer, user_message)
    if not invented:
        return answer
    print(f"[AskASU] answer states {invented} BD, not in the documents - regenerating", flush=True)
    retry = messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": (
            f"Your answer states {', '.join(invented)} BD, which does not appear in the documents - it "
            "looks calculated. Rewrite the same answer, in the same language, quoting only amounts that "
            "are written in the context. Where the documents give only a fee per credit hour, or only a "
            "yearly figure, say exactly that instead of working out a total. Give only the corrected answer."
        )},
    ]
    corrected = _complete(client, retry, temperature=0.2, reasoning_effort="low")
    if corrected and len(_invented_amounts(corrected, user_message)) < len(invented):
        return corrected
    return answer


# Course codes and credit-hour figures, checked the same way as BD amounts
# (2026-12-05 evaluation, Q1): a figure the answer states must be in the
# context the model saw. Only codes with a real course prefix count ("YEAR
# 2025" also matches CODE_PATTERN).
_CREDIT_HOURS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:-\s*)?(?:credit[\s-]+hours?|credit\s+hrs?|CH\b|cr\.?\s*h\b)", re.I)
_course_prefixes_cache = None


def _course_prefixes():
    global _course_prefixes_cache
    if _course_prefixes_cache is None:
        _course_prefixes_cache = {code.split()[0] for code in build_code_glossary()}
    return _course_prefixes_cache


def _invented_codes_and_hours(answer, user_message):
    answer = answer.translate(_ARABIC_DIGITS)
    known_codes = {m.group(1) + m.group(2) for m in CODE_PATTERN.finditer(user_message.upper())}
    codes = sorted({f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(answer.upper())
                    if m.group(1) in _course_prefixes() and m.group(1) + m.group(2) not in known_codes})
    known_numbers = {_normalise_number(n) for n in re.findall(r"\d[\d,  ]*(?:\.\d+)?", user_message)}
    hours = sorted({_normalise_number(m.group(1)) for m in _CREDIT_HOURS.finditer(answer)}
                   - known_numbers)
    return codes, hours


def _fix_invented_codes_and_hours(answer, messages, user_message, client):
    """Regenerate once if the answer names a course code, or states a number of
    credit hours, that the context never gives - the BD-amount check
    (_fix_invented_amounts) extended to the other figures a student acts on.

    (It would not have caught the evaluation's Q1 by itself - BA698 and its
    "21 Credit Hours" WERE in the context, as the MBA's Thesis; that was a
    mis-attribution, handled by the programme note in ask(). It catches the
    other half of the risk: a code or credit-hour figure with no source.)"""
    codes, hours = _invented_codes_and_hours(answer, user_message)
    if not (codes or hours):
        return answer
    invented = codes + [f"{h} credit hours" for h in hours]
    print(f"[AskASU] answer states {invented}, not in the documents - regenerating", flush=True)
    retry = messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": (
            f"Your answer states {', '.join(invented)}, which does not appear in the documents. Rewrite the "
            "same answer, in the same language, using only course codes and credit-hour figures that are "
            "written in the context. If the context doesn't give the figure, say it isn't specified. Give only "
            "the corrected answer."
        )},
    ]
    corrected = _complete(client, retry, temperature=0.2, reasoning_effort="low")
    if corrected and sum(map(len, _invented_codes_and_hours(corrected, user_message))) < len(invented):
        return corrected
    return answer


def _state_code_ownership(answer, retrieval_question, question):
    """Make sure an answer about a module code that isn't in the programme the
    student named says so. The note asks for it first, but 1 run in 3 said
    only "ASU_6_IGP is a module of the BEng (Hons) Mechanical Engineering"
    (correct, yet silent on the BA (Hons) Business Management the student
    asked about). Deterministic, like the Saudi Arabia -> Bahrain fix."""
    for code, named, owners, _same_level in asu_code_ownership_mismatches(retrieval_question):
        named_text = " / ".join(n.replace(" Hons ", " (Hons) ") for n in named)
        owner_text = " / ".join(o.replace(" Hons ", " (Hons) ") for o in owners)
        said = re.search(r"\b(?:not|isn['’]t|doesn['’]t)\b[^.]{0,120}" + re.escape(named_text.split(" / ")[0]), answer) \
            or re.search(r"(?:ليس|لا ينتمي|لا يوجد)[^.]{0,120}" + re.escape(named_text.split(" / ")[0]), answer)
        if said:
            continue
        if ARABIC_CHARS.search(question):
            lead = f"ملاحظة: {code} ليس من مقررات برنامج {named_text}، بل هو من مقررات برنامج {owner_text}."
        else:
            lead = f"{code} is not a module of the {named_text} - it belongs to the {owner_text}."
        answer = lead + "\n\n" + answer
    return answer


def _arabic_share(text):
    letters = [ch for ch in text if ch.isalpha()]
    return sum(1 for ch in letters if ARABIC_CHARS.match(ch)) / len(letters) if letters else 0.0


def _fix_answer_language(answer, messages, question, client):
    """Regenerate once if the answer is in the other language from the
    question. The prompt says to reply in the question's language, but "What
    are the entry requirements for the Arabic-taught Bachelor in Law
    programme...?" came back in Arabic (1 of 2, 2026-12-05 evaluation
    re-run) - the word "Arabic" in an English question. Deterministic, like
    the country check."""
    asked_arabic = bool(ARABIC_CHARS.search(question))
    share = _arabic_share(answer)
    if (asked_arabic and share >= 0.3) or (not asked_arabic and share < 0.3):
        return answer
    language = "Arabic" if asked_arabic else "English"
    print(f"[AskASU] answer is not in {language} - regenerating", flush=True)
    retry = messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": f"The student asked in {language}. Give the same answer in {language} only."},
    ]
    corrected = _complete(client, retry, temperature=0.2, reasoning_effort="low")
    if corrected and (_arabic_share(corrected) >= 0.3) == asked_arabic:
        return corrected
    return answer


def _fix_foreign_countries(answer, messages, user_message, client):
    """Regenerate once if the answer names a country the documents never
    mention.

    A prompt rule wasn't enough: asked in Arabic for the CS Bridging
    Programme's entry requirements, whose brochure says "from the Kingdom of
    Bahrain or an equivalent qualification from outside the Kingdom", the
    answer said Saudi Arabia (المملكة العربية السعودية) in 8 of 8 runs. This
    check is deterministic: it compares the answer with the context the model
    was actually given."""
    wrong = sorted({needed for pattern, needed in _COUNTRY_CHECKS.items()
                    if pattern in answer and needed.lower() not in user_message.lower()})
    if not wrong:
        return answer
    print(f"[AskASU] answer named {wrong}, which the documents don't mention - regenerating", flush=True)
    retry = messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": (
            f"Your answer mentions {', '.join(wrong)}, which does not appear anywhere in the documents. "
            "ASU is in the Kingdom of Bahrain, and \"the Kingdom\" in these documents means the Kingdom of "
            "Bahrain (مملكة البحرين). Rewrite the same answer, in the same language, naming only what the "
            "documents name. Give only the corrected answer."
        )},
    ]
    corrected = _complete(client, retry, temperature=0.2, reasoning_effort="low")
    still_wrong = corrected and any(p in corrected and n.lower() not in user_message.lower()
                                    for p, n in _COUNTRY_CHECKS.items())
    answer = corrected if corrected and not still_wrong else answer

    # Last resort, for the one failure actually observed: the retry still said
    # Saudi Arabia in 5 of 8 runs. When the documents never mention Saudi
    # Arabia, the "Kingdom" being translated can only be the Kingdom of Bahrain
    # (ASU's own country, and the only kingdom in the sources), so the name is
    # replaced. Other countries have no single correct replacement, so they
    # get the retry only.
    if "saudi" not in user_message.lower():
        for wrong_name, right_name in (("المملكة العربية السعودية", "مملكة البحرين"),
                                       ("السعودية", "البحرين"),
                                       ("Kingdom of Saudi Arabia", "Kingdom of Bahrain"),
                                       ("Saudi Arabia", "Bahrain")):
            if wrong_name in answer:
                print(f"[AskASU] replacing {wrong_name!r} with {right_name!r} (not in the documents)", flush=True)
                answer = answer.replace(wrong_name, right_name)
    return answer


def ask(question, client, history=None, current_topic=""):
    history = history or []

    retrieval_question, updated_topic = condense_question(history, question, client, current_topic)
    # The rewritten question is supposed to spell out an unambiguous topic (e.g.
    # "Bachelor of Computer Science" rather than just "Computer Science"), but
    # that depends on the condensing LLM actually following that instruction
    # every time. The topic is already tracked reliably turn-to-turn (that's the
    # whole point of persisting it independently - see condense_question's
    # docstring), so it's prepended to what's actually searched on rather than
    # trusting it to have been woven into the question sentence itself. This is
    # what disambiguates a program family like Bachelor vs Master Computer
    # Science for retrieve.py's deterministic rerank, even on a turn where the
    # LLM rewrite forgot to spell it out.
    search_query = f"{updated_topic} — {retrieval_question}" if updated_topic else retrieval_question
    chunks = retrieve(search_query, top_k=TOP_K)
    debug = {
        "topic_before": current_topic,
        "topic_after": updated_topic,
        "retrieval_question": retrieval_question,
        "search_query": search_query,
        "chunks": [(c["source"], c["page"], c["match_type"]) for c in chunks[:MAX_CONTEXT_CHUNKS]],
    }
    if not chunks:
        return "I couldn't find anything relevant in the documents to answer that.", [], updated_topic, debug

    glossary = get_relevant_glossary(retrieval_question, chunks[:MAX_CONTEXT_CHUNKS])
    prereqs = get_relevant_prereqs(retrieval_question, chunks[:MAX_CONTEXT_CHUNKS], programme_text=search_query)
    # Two independent ways to find a semester plan to attach: whichever source
    # the retrieved chunks happen to belong to, AND whichever program the
    # search text names outright. The second one is the reliable one - a
    # question like "what should I take my first year" doesn't semantically
    # resemble a table of course codes, so the table chunk can easily miss
    # top_k even when the program itself is unambiguous. Merged rather than
    # either-or, since the chunk-based one costs nothing extra when it does
    # happen to agree.
    semester_plans = {
        **get_relevant_semester_plan(chunks[:MAX_CONTEXT_CHUNKS]),
        **get_semester_plan_for_text(search_query),
    }
    context = build_context(chunks, glossary, prereqs, semester_plans)
    # The BA (Hons) Business Management plan has no "Year N - First Semester"
    # headers (it's laid out by Level, two semesters per line), so it gets its
    # own one-module-per-line reference whenever its study plan or one of its
    # modules is in play. Not for every question naming the programme: with
    # the 29-line list attached, an entry-requirements answer left out the
    # "Direct Entry to Level 4" route in 3 of 4 runs.
    bm_modules = undescribed_business_management_modules(retrieval_question, programme_text=search_query)
    if bm_modules or any(c["source"].startswith(BM_PREFIX + "-Study-Plan") for c in chunks[:MAX_CONTEXT_CHUNKS]):
        context += "\n\n---\n\n" + business_management_plan_reference()
    user_message = f"Context:\n\n{context}\n\nQuestion: {question}"
    # A course the question asks about whose prerequisite differs between
    # programmes gets a reminder right after the question. Only having it in
    # the prerequisite reference (mid-context) wasn't enough: asked "What is
    # the prerequisite for CSC 441?", the model answered with one programme's
    # version - or a blend - in 5 of 5 runs, because most of the retrieved
    # text came from the other programme.
    asked_codes = {f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(retrieval_question.upper())}
    # "What degrees / PhDs / programmes are available?" - the complete list of
    # programmes with documents in the corpus (retrieve.programme_catalogue),
    # for the level(s) asked about. The only list the model had before was the
    # Student Handbook's tuition table, which has no PhDs and misses newer
    # programmes; "what phds are available to take" named 1-2 of the 4.
    if ENUMERATION_QUESTION.search(retrieval_question):
        catalogue = programme_catalogue()
        levels = levels_asked(retrieval_question)
        titles = {"Bachelor": "Bachelor's level (incl. the Dual Award (Hons) degrees, tracks and Bridging programmes)",
                  "Master": "Master's", "PhD": "PhD (doctoral, 3 years, 54 credit hours each)"}
        listing = "\n".join(f"{titles[level]} - {len(catalogue[level])}:\n" + "\n".join(f"- {name}" for name in catalogue[level])
                            for level in levels if catalogue[level])
        user_message += (
            "\n\nNote: this is the COMPLETE list of ASU programmes in AskASU's documents for what was asked:\n"
            f"{listing}\n"
            "List every one of them (grouped by level), not a selection - do not stop at the programmes that "
            "happen to appear in the context above. The Student Handbook's tuition table is an older list: it "
            "has no PhD programmes and leaves out some newer ones, so don't treat it as complete. Do not add "
            "programmes that are not in this list."
        )
    # A module code that isn't in the programme the student named (2026-12-05
    # re-run, Q22: ASU_6_IGP - BEng Mechanical Engineering's - asked about
    # "in the BA (Hons) Business Management programme" was placed in BM's
    # Year 4). Stated up front so the model doesn't fit it into the named plan.
    pretty = lambda label: label.replace(" Hons ", " (Hons) ")
    for code, named_progs, owners, same_level in asu_code_ownership_mismatches(retrieval_question):
        user_message += (
            f"\n\nNote: {code} is NOT a module of the {' / '.join(map(pretty, named_progs))} - it does not "
            f"appear in that programme's study plan. It is a module of the {' / '.join(map(pretty, owners))}. "
            "Say this first and plainly. Do not give it a year, semester, level or credits in the "
            f"{' / '.join(map(pretty, named_progs))}."
            + (f" That programme's own modules at the same level are: {', '.join(same_level)}." if same_level else "")
            + " If the question is really about that programme's modules without published descriptions, "
            "you can also answer that part."
        )
    # A course-requirement question that names no programme (2026-12-05
    # evaluation, Q1: "How many credit hours must a student complete before
    # registering for the internship or graduation project?"). The answer
    # stitched two programmes' rows into one general rule - "graduation
    # project (BA698) at least 21 CH": BA698 is the MBA's Master's Thesis.
    # Each piece of context carries its document name, but that wasn't
    # enough; the programmes are now named next to the question.
    if not named_programmes_in(search_query) and _REQUIREMENT_QUESTION.search(retrieval_question):
        by_programme = {}
        for c in chunks[:MAX_CONTEXT_CHUNKS]:
            if c["source"].startswith(GENERAL_DOCUMENT_PREFIXES):
                continue
            codes = [f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(c["text"].upper())
                     if m.group(1) in _course_prefixes()]
            if codes:
                found = by_programme.setdefault(program_label(c["source"]), [])
                found += [code for code in codes if code not in found]
        if by_programme:
            listing = "; ".join(f"{prog} ({', '.join(codes[:4])}{', ...' if len(codes) > 4 else ''})"
                                for prog, codes in sorted(by_programme.items()))
            user_message += (
                "\n\nNote: the question does not name a programme. The Student Handbook's rules apply to every "
                f"programme, but the course rows in the context belong to particular programmes: {listing}. "
                "Give the university-wide rule where the context states one. Anything taken from one "
                "programme's course row must be given as THAT programme's (name it) - never as a general rule - "
                "and never present a Master's or PhD course (a Thesis, an Applied Project) as a Bachelor's "
                "graduation project. If the answer depends on the programme and no university-wide rule is "
                "given, say so and ask which programme the student is in."
            )
    # ... and the graduation project specifically: the Student Handbook has no
    # graduation-project rule (7.10.1 is the INTERNSHIP's 90 credit hours).
    # Given the CS Graduation Project row, answers said the 90 credit hours
    # applied "regardless of the programme" (3 of 3).
    if undergraduate_only(search_query) and re.search(r"graduation\s+projects?", retrieval_question, re.I):
        user_message += (
            "\n\nNote: the Student Handbook sets the INTERNSHIP rule for all programmes (90 credit hours "
            "completed, 7.10.1). It has NO university-wide rule for the graduation project: each Bachelor "
            "programme sets its own prerequisite. Example from the documents: in the Bachelor in Computer "
            "Science, CSC 425 Graduation Project 1 requires CSC 241 and 90 credit hours; other programmes differ "
            "(some require only earlier courses). So say the internship's 90 credit hours apply university-wide, "
            "give the graduation-project figure only as the Computer Science example (named as such), never as a "
            "general rule, and ask which programme the student is in."
        )
    differing = {code: prereqs[code] for code in sorted(asked_codes) if prereqs.get(code, "").startswith("DIFFERS BY PROGRAMME")}
    if differing:
        lines = "\n".join(f"- {code}: {value[len('DIFFERS BY PROGRAMME - '):]}" for code, value in differing.items())
        user_message += (
            "\n\nNote: this course's prerequisite is different in different programmes:\n"
            f"{lines}\n"
            "If the student named one of these programmes (in this question or earlier in the "
            "conversation), answer for that programme only. Otherwise give every programme's "
            "version, each with its programme name - do not merge them or pick one."
        )
    # A course the question asks about that has NO description anywhere in
    # ASU's documents (ACC 201 and ACC 202 at the time of writing) gets a note
    # too: with only its title and study-plan row in the context, the model
    # was seen inventing what such a course "covers" from its title.
    # A course named by TITLE counts too (PPL704 "Advanced Studies in Media
    # Legislation", whose printed description - PBA733 Insurance and Risk
    # Management's text - was left out on purpose: decided with Omar
    # 2026-12-04 to answer "not described").
    named = asked_codes or codes_named_by_title(retrieval_question)
    # one title, courses in different programmes ("Data Driven Decision
    # Making" = MCS625 in the Master in CS and BA603 in the MBA): asked
    # without a programme, the answer covered MCS625 only
    if not asked_codes and len(named) > 1:
        owners = {code: sorted(programmes_printing_code(code)) for code in sorted(named)}
        if len({tuple(v) for v in owners.values()}) > 1:
            listing = "; ".join(f"{code} ({', '.join(p) or 'programme not identified'})" for code, p in owners.items())
            user_message += (
                f"\n\nNote: the course title in this question belongs to more than one course: {listing}. "
                "If the student named a programme (in this question or earlier), answer for that programme's "
                "course only. Otherwise cover each course, labelled with its code and programme."
            )
    undescribed = sorted(code for code in named if code not in described_codes())
    if undescribed:
        user_message += (
            f"\n\nNote: there is no course description for {', '.join(undescribed)} in ASU's documents - "
            "only what the context shows (its title, prerequisite and place in the study plan). "
            "Whenever the student asks about the course (what it is or what it covers), give those "
            "details and say that its content isn't described in the available material; do not "
            "infer it from the title or from other courses."
            # "What is MCS625?" got title / semester / credits but no word that
            # the content is undescribed (2 of 3) - the note used to say "if
            # asked what the course covers" only
        )
    # Same risk, whole programme: ASU never published module descriptors for
    # the BA (Hons) Business Management, so the documents give each module's
    # title, code, level and credits only. Its codes (ASU_6_SML) aren't
    # CODE_PATTERN codes, so they need their own check.
    # BEng (Hons) Civil Engineering course count: the brochure's "49 Courses"
    # is the OLD curriculum's total, and the new study plan prints no count.
    # Asked "How many courses is Civil Engineering?", the model counted the
    # plan's rows itself and gave 28, 29 or 24 depending on the run. Decided
    # with Omar (2026-12-04): say the count is unconfirmed until ASU replies.
    # Same for BEng (Hons) Mechanical Engineering, whose brochure says "32
    # Courses" (also the old curriculum's) against the same 24 + 4 layout.
    is_count_question = (re.search(r"\b(?:how\s+many|number\s+of|count|total)\b", search_query, re.I)
                         and re.search(r"\b(?:courses?|modules?|subjects?|classes)\b", search_query, re.I))
    # Master in Computer Science: the brochure's "11 Courses" is the Applied
    # Project option's count; the Thesis option has 10. Asked about the
    # thesis option, the model said 11 and listed "MCS691" in Year 2 Semester
    # 2 - it read the prerequisite "MCS691 + Pass 75% of the study plan
    # courses" as a course.
    if is_count_question and re.search(r"\bmaster", search_query, re.I) \
            and re.search(r"\bcomputer\s+science\b", search_query, re.I):
        user_message += (
            "\n\nNote: the Master in Computer Science has two options with different course counts (36 credit "
            "hours either way). Applied Project option: 11 courses - Year 1: MCS691, MCS611, MCS612, MCS613, "
            "MCS624, MCS631; Year 2 Semester 1: MCS625, MCS642 and one elective; Year 2 Semester 2: one "
            "elective and MCS698 Applied Project (6 credit hours). Thesis option: 10 courses - the same six in "
            "Year 1; Year 2 Semester 1: MCS642 and two electives; Year 2 Semester 2: MCS699 Thesis. The "
            "brochure's '11 Courses' is the Applied Project count. If the student names an option, give that "
            "option's count; otherwise give both. In Year 2 Semester 2, 'MCS691 + Pass 75% of the study plan "
            "courses' is the prerequisite of MCS698 / MCS699, not a course."
        )
    # Master in Computer Science: "track" means two different things. The
    # brochure's "specialized tracks" are Artificial Intelligence and Cyber
    # Security; the study plan's two OPTIONS are Applied Project / Thesis.
    # Asked "What are the two specialisation tracks ... and how many credit
    # hours is each?", one answer gave only AI / Cyber (36 h total), the
    # evaluation expected the options (6 / 9 h) - both are right, and the
    # documents give no per-track credit split (2026-12-05 evaluation, Q4).
    if re.search(r"\bmaster", search_query, re.I) and re.search(r"\bcomputer\s+science\b", search_query, re.I) \
            and re.search(r"\b(?:tracks?|speciali[sz]\w*|options?|thesis|applied\s+project|streams?)\b",
                          search_query, re.I):
        user_message += (
            "\n\nNote: for the Master in Computer Science, 'track' can mean two things - give both when the "
            "question doesn't make clear which. (1) Specialisation tracks (brochure): Artificial Intelligence "
            "and Cyber Security; the documents give no separate credit-hour figure per specialisation - the "
            "programme is 36 credit hours. (2) The two options for completing the degree (study plan): Applied "
            "Project option - MCS698 Applied Project, 6 credit hours; Thesis option - MCS699 Thesis, 9 credit "
            "hours; 36 credit hours either way."
        )
    # Master in Law (added 2026-12-05): ASU publishes no year-by-year study
    # plan (both Curriculum links serve the Course Description), so its
    # structure comes from the description's headings only - and three things
    # aren't printed: how many of a path's 5 electives are taken (9 credit
    # hours = 3 courses - inferred), anything about the "Applied Project"
    # option beyond its name, and which semester/year any course is in.
    if re.search(r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+laws?\b", search_query, re.I) and re.search(
            r"\b(?:electives?|courses?|subjects?|modules?|paths?|tracks?|structure|study\s+plan|plan|semesters?|years?|"
            r"applied\s+project|project|thesis|credit|compulsory|required|options?)\b", search_query, re.I):
        user_message += (
            "\n\nNote on the Master in Law's structure (36 credit hours, 3 per course): Programme compulsory "
            "courses ML601, ML611, ML651 (9 credit hours); path compulsory courses (9 credit hours) - Private Law "
            "path: MCL620, ML614, ML681; Public Law path: ML661, ML631, ML641; path electives (9 credit hours) - "
            "Private Law path: ML612, ML613, ML615, MCL622, MCL629; Public Law path: ML632, ML633, ML634, ML642, "
            "ML671; ML600 Thesis (9 credit hours, compulsory for both paths in the thesis option). The documents "
            "list 5 electives per path but only 9 credit hours of electives, so a student takes 3 of the 5 - say "
            "this is worked out from the credit hours (the documents don't state the number); never say a "
            "student takes all 5. The '10 Courses + Applied Project' option is only named: no document gives the "
            "Applied Project's code, credit hours or content, or which course makes up the tenth - if asked about "
            "it, say it isn't described. ASU publishes no year-by-year study plan for this programme, so do not "
            "assign courses to years or semesters."
        )
    # Master in Commercial Law (added 2026-12-05): its plan is the thesis
    # option only - the brochure's "10 Courses + Applied Project" option has
    # no row, code, credit hours or description anywhere; the 8 electives
    # sit under "(9 credit hours)" (3 courses - inferred); the plan's Year 2
    # Semester 2 "MCL600 Continuity in Thesis" (0 credit hours) is not a course.
    if re.search(r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+commercial\s+laws?\b", search_query, re.I) and re.search(
            r"\b(?:electives?|courses?|subjects?|modules?|structure|study\s+plan|plan|semesters?|years?|"
            r"applied\s+project|project|thesis|credit|compulsory|required|options?|continuity)\b", search_query, re.I):
        user_message += (
            "\n\nNote on the Master in Commercial Law's structure (36 credit hours): 6 compulsory courses (18 "
            "credit hours: ML601, MCL620, MCL621, MCL623, MCL624, MCL630), 3 electives (9 credit hours) chosen "
            "from 8 (MCL625, MCL626, MCL627, MCL628, MCL629, MCL641, ML611, ML615) - the documents list 8 "
            "electives under '9 credit hours', so a student takes 3 of them (say this is worked out from the "
            "credit hours) - and MCL600 Thesis (9 credit hours, Year 2 Semester 1, prerequisite 21 credit hours "
            "including ML601). The study plan's Year 2 Semester 2 row 'MCL600 Continuity in Thesis' (no credit "
            "hours) is continued registration in the thesis, not another course. The brochure also names a "
            "'10 Courses + Applied Project' option, but NO document gives an Applied Project course, code, "
            "credit hours or description for this programme - if asked about it, say it is only named and not "
            "documented; do not describe one."
        )
    # Master of Accounting and Finance (added 2026-12-05): its study plan and
    # course descriptions DISAGREE (unresolved - reported to Omar). Plan: BA602
    # Research Methods + BA603 Data Analytics and Decision Making (the MBA's
    # codes/titles) in Year 1 S1, MAF604 / MAF658 electives. Descriptions: no
    # BA602 / BA603; MAF691 Methods of Scientific Research and Applied
    # Statistics (the Thesis prerequisite) instead, and MAF604 / MAF658
    # compulsory. The MBA's BA602 / BA603 descriptions must not be used.
    maf_named = re.search(r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+accounting\s*(?:and|&)\s*finance\b",
                          search_query, re.I)
    maf_codes = asked_codes & {"BA 602", "BA 603", "MAF 691", "MAF 604", "MAF 658"}
    hrm_named = re.search(r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+human\s+resources?\s+management\b|"
                          r"\bmaster(?:'s|’s|s)?\s+(?:in|of)\s+hrm?\b", search_query, re.I)
    if (maf_named and (maf_codes or re.search(
            r"\b(?:research|data\s+analytics|statistics|electives?|courses?|subjects?|structure|study\s+plan|plan|"
            r"semesters?|years?|compulsory|required|thesis|applied\s+project|project)\b", search_query, re.I))) \
            or (asked_codes & {"MAF 691"}):
        # (first version described the conflict in prose; asked for the
        # compulsory courses, the model blended the two versions - MAF658 as a
        # plan compulsory course, MAF603 / MAF631 / MAF653 missing - so the two
        # versions are now spelled out as separate lists)
        user_message += (
            "\n\nNote: the Master of Accounting and Finance's two curriculum documents DISAGREE, and ASU has not "
            "confirmed which is current. Keep the two versions separate - never mix them.\n"
            "VERSION A - the study plan (give this one first): compulsory courses - Year 1 Semester 1: BA602 "
            "Research Methods, BA603 Data Analytics and Decision Making, MAF624 Advanced Management Accounting; "
            "Year 1 Semester 2: MAF603 Advanced Corporate Reporting, MAF650 Advanced Financial Management; Year 2 "
            "Semester 1: MAF631 Advanced Tax Accounting, MAF653 Investment Portfolio Management; plus elective "
            "slots (Year 1 Semester 2, Year 2 Semester 1, and Year 2 Semester 2 on the Applied Project track) "
            "filled from 7 electives: ECO601 Managerial Economics, MAF660 Advanced Audit, MAF604 Advanced "
            "Financial Analysis, MAF671 Advanced Accounting Information Systems, MAF654 Islamic Finance, MAF651 "
            "Entrepreneurial Finance, MAF658 Financial Risk Analysis and Management; Year 2 Semester 2: MAF698 "
            "Thesis (9 credit hours) or an elective + MAF697 Applied Project (6 credit hours).\n"
            "VERSION B - the course descriptions: compulsory courses MAF624, MAF650, MAF691 Methods of Scientific "
            "Research and Applied Statistics for Accounting and Finance, MAF603, MAF653, MAF631, MAF658 Financial "
            "Risk Analysis and Management, MAF604 Advanced Financial Analysis; only 5 electives - MAF651, MAF654, "
            "ECO601, MAF660, MAF671 (titles as above; MAF604 and MAF658 are compulsory in this version, not "
            "electives); Thesis MAF699 (prerequisite MAF691 + 24 credit hours). Version B has no BA602 or BA603.\n"
            "Use only these titles - never invent a course title.\n"
            "So: BA602 / BA603 are in the study plan but NOT described in this programme's documents - do not "
            "describe them using the Master in Business Administration's descriptions; MAF691 (described) may be "
            "the intended research course - say this is not confirmed. MAF698 (plan) and MAF699 (descriptions) "
            "are the same Thesis. MAF697 Applied Project has no description. When the question is about the "
            "structure or the compulsory courses, give version A, then say briefly how version B differs. When "
            "it is about the research methods / data analytics course, answer that directly: the study plan "
            "lists BA602 Research Methods (and BA603 Data Analytics and Decision Making), which are not described "
            "for this programme; its course descriptions describe MAF691 instead (summarise MAF691's "
            "description), which may be the intended course - not confirmed."
        )
    elif hrm_named and asked_codes & HRM_PLAN_MBA_CODES:
        # Master in Human Resources Management (added 2026-12-05): its study
        # plan lists the MBA's BA602 / BA603 / BA653 / BA663 (same code and
        # title), its own course descriptions don't describe them (ASU's plan
        # and descriptions use mostly different codes - left unreconciled,
        # Omar's decision). Say where a description comes from.
        codes = ", ".join(sorted(asked_codes & HRM_PLAN_MBA_CODES))
        user_message += (
            f"\n\nNote: {codes} is listed in the Master in Human Resources Management's study plan, but that "
            "programme's own course descriptions do not describe it. The only description in the documents is "
            "the Master in Business Administration's (same code and title). If you describe it, say the "
            "description comes from the Master in Business Administration's documents, not the Master in Human "
            "Resources Management's."
        )
    elif not maf_named and asked_codes & {"BA 602", "BA 603"} and not re.search(
            r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+business\s+administration\b|\bmba\b", search_query, re.I):
        user_message += (
            "\n\nNote: BA602 / BA603 are Master in Business Administration courses (described in its documents). "
            "The Master of Accounting and Finance's and the Master in Human Resources Management's study plans "
            "also list them, but those programmes' own course descriptions do not describe them. Answer for the "
            "Master in Business Administration, and if you mention the other two, say they are not described "
            "for them."
        )
    # Course codes shared by the Master in Law and the Master in Commercial
    # Law with a different status in each (ML611, MCL620) - same idea as the
    # PhDs' status note
    for code in sorted(asked_codes | named):
        if code in MASTER_LAW_SHARED_STATUS:
            parts = "; ".join(f"{status} in the {prog}" for prog, status in MASTER_LAW_SHARED_STATUS[code].items())
            user_message += (
                f"\n\nNote: {code} is a course of both the Master in Law and the Master in Commercial Law (same "
                f"code and title) with a different status: {parts}. If the student named one of these "
                "programmes, answer for that programme; otherwise give its status in each."
            )
    # Codes shared by the Master in Political Science and the Master in
    # International Relations with a different status / semester in each
    # (POL643, POL642)
    for code in sorted(asked_codes | named):
        if code in POLITICAL_MASTERS_SHARED_STATUS:
            parts = "; ".join(f"{status} in the {prog}"
                              for prog, status in POLITICAL_MASTERS_SHARED_STATUS[code].items())
            user_message += (
                f"\n\nNote: {code} is a course of both the Master in Political Science and the Master in "
                f"International Relations (same code, title and description) with a different status or semester: "
                f"{parts}. If the student named one of these programmes, answer for that programme; otherwise "
                "give it for each."
            )
    # (the Civil Engineering (Bridging) brochure's "26 Courses" matches its plan
    # - 23 modules + 3 HEC courses - so it gets no note)
    for programme, trigger, brochure_count in (("BEng (Hons) Civil Engineering",
                                                r"^(?![\s\S]*\bbridging\b)[\s\S]*\bcivil\s+engineering\b", 49),
                                               ("BEng (Hons) Mechanical Engineering",
                                                r"^(?![\s\S]*\bbridging\b)[\s\S]*\bmechanical\s+engineering\b", 32),
                                               ("BEng (Hons) Architectural Engineering",
                                                r"^(?![\s\S]*\bbridging\b)[\s\S]*\barchitectural\s+engineering\b", 49),
                                               ("BEng (Hons) Electrical and Electronic Engineering",
                                                r"^(?![\s\S]*\bbridging\b)[\s\S]*"
                                                r"(?<!introduction to )\belectrical\s+(?:(?:and|&)\s+electronic\s+)?engineering\b", 32)):
        if is_count_question and re.search(trigger, search_query, re.I):
            user_message += (
                f"\n\nNote: the number of courses in the {programme} is not confirmed by the "
                f"available documents. The programme brochure says {brochure_count} courses, but that does "
                "not match the current study plan, which prints no total: it lists 24 modules worth 20 CATS "
                "each (480 CATS in all) plus four 0-CATS requirements (Bahrain Civilisation and History, "
                "Human Rights, Arabic Language, and the Year 3 Internship). Say that the exact number of "
                "courses is not confirmed, give both of these, and suggest confirming with the College of "
                "Engineering. Do not state a single course count as fact."
            )
    # BEng (Hons) Civil Engineering (Bridging) has no fee table in the corpus
    # (ASU publishes one - "Fees structure for bridging Engineering programs"
    # - but it hasn't been added; left for the dedicated fees pass). Without
    # this note the model quoted the Handbook's 6,750 BHD for the 4-year BEng
    # Civil Engineering as the Bridging fee (3 of 3). Same gap for the BEng
    # (Hons) Mechanical Engineering (Bridging).
    # "cheaper": "Which is cheaper, the PhD in Accounting or the PhD in Public
    # Law?" got no fee note, and the model worked out a total itself
    is_fee_question = re.search(r"\b(?:fees?|costs?|tuition|price|pay|scholarships?|how\s+much|expensive|cheap(?:er|est)?)\b",
                                search_query, re.I)
    for word, name in (("civil", "Civil Engineering"), ("mechanical", "Mechanical Engineering"),
                       ("architectural", "Architectural Engineering"),
                       ("electric(?:al)?", "Electrical and Electronic Engineering")):
        if is_fee_question and re.search(rf"\bbridging\b[\s\S]*\b{word}\b|\b{word}\b[\s\S]*\bbridging\b",
                                         search_query, re.I):
            user_message += (
                f"\n\nNote: the available documents contain no fee table for the BEng (Hons) {name} "
                "(Bridging) programme. The BEng fee figures in the documents (the fee "
                "table's 7,560 / 6,480 BD and the Handbook's 6,750 BHD) are for the 4-year BEng "
                "programmes, not the Bridging programme. Say that the Bridging programme's fees are not "
                "in the available documents and suggest contacting ASU; do not give another "
                "programme's figures as its fees."
            )
    # PhD course codes whose status differs by programme (PAC713: compulsory in
    # the PhD in Accounting, elective in the PhD in Business Administration;
    # PBA751 the other way round) - same idea as the "prerequisite differs
    # by programme" note above.
    for code, by_programme in phd_status_differences(retrieval_question):
        parts = "; ".join(f"{status} in the {programme}" for programme, status in sorted(by_programme.items()))
        user_message += (
            f"\n\nNote: {code} is in both PhD programmes with a different status: {parts}. If the "
            "student named one of these programmes (in this question or earlier), answer for that "
            "programme only. Otherwise give its status in each programme."
        )
    # PhD fees: none of the 12 PhD PDFs has a fee figure; they come from the
    # Fees tab of each PhD's web page (PhD-Programme-Fees-ASU-Website.txt).
    # Two pairs with identical boilerplate and DIFFERENT tables (400 BHD /
    # 20% vs 350 BHD / 10%), and the Law pair's credit-hour subtotal (18,900)
    # equals the other pair's final cost (18,900) - so the named programme's
    # own rows are repeated here, as for the LLB / BM. Before the fee source
    # existed, the model gave the Bachelor's 92.700 BD per credit hour (2 of 2).
    phd_fees = phd_fee_lines(search_query) if is_fee_question else {}
    if phd_fees:
        rows = "\n".join(f"- {line}" for lines in phd_fees.values() for line in lines)
        others = sorted(set(_ALL_PHDS) - set(phd_fees))
        user_message += (
            f"\n\nNote: these are the fee figures for the {' and the '.join(phd_fees)} (all amounts in BHD):\n"
            f"{rows}\n"
            + ("First answer what the student actually asked (for a comparison, say which programme costs "
               "less, using the final costs below; programmes with the same final cost cost the same). "
               if len(phd_fees) > 1 else
               "Do not compare this programme's cost with other programmes. ")
            + "Give these figures exactly as written, every item before and after: the credit hour "
            "fees and the semester registration fees each with their full working as written (rate x "
            "number of credit hours or semesters = amount), the total cost, the 130 BHD programme-launch "
            "scholarship and the final cost. Do not recalculate or round them."
            # without "full working", Private Law answers gave the rates but
            # dropped the 17,010 / 1,750 amounts (2 of 2)
            + (f" Do not use the figures of the {' or the '.join(others)} - the PhDs do not all have the same fees."
               if others else "")
            # an English question about the PhD in Public Law got its (then
            # "no fees") answer in Arabic (3 of 4, then 6 of 6 with "reply in
            # the language of the question") - naming the language fixed it
            + (" Answer in Arabic." if ARABIC_CHARS.search(question) else " Answer in English.")
        )
    # ASU_6_PRO Project in the Mechanical and Electrical Bridging programmes:
    # both descriptors say the module "will spread over the first and second
    # semesters of Year 4" (same boilerplate - the 4-year programme's
    # wording). Both Bridging plans list it as a single 40-credit row in
    # Year 2, First Semester (Level 6).
    pro_bridging = re.search(r"\bbridging\b[\s\S]*\b(?:mechanical|electric(?:al)?)\b"
                             r"|\b(?:mechanical|electric(?:al)?)\b[\s\S]*\bbridging\b", search_query, re.I)
    if (re.search(r"\bASU[ _]?6[ _]+PRO\b", search_query, re.I)
            or (pro_bridging and re.search(r"\bproject\b", search_query, re.I))):
        user_message += (
            "\n\nNote: in the BEng (Hons) Mechanical Engineering (Bridging) and Electrical and "
            "Electronic Engineering (Bridging) study plans, ASU_6_PRO Project is listed in Year 2, First "
            "Semester (Level 6, 40 credits). Its module descriptors say it spreads over the first and "
            "second semesters of \"Year 4\" - that wording comes from the 4-year programmes. If you "
            "mention when it is taken, give the study plan's Year 2, First Semester, and note that the "
            "descriptor's wording differs."
        )
    # Asked "What are the entry requirements for Business Management?", the
    # model gave only the Foundation / Year 1 route in 5 of 9 runs and called
    # Level 4 "the fourth year" in 2 - the brochure lists two routes, and the
    # study plan puts Level 4 in Year 2.
    if (re.search(r"\bbusiness\s+management\b", search_query, re.I)
            and re.search(r"\b(entry|admission|admit|requirements?|eligib\w*|apply|ielts|a-levels?|ib|cbse)\b", search_query, re.I)):
        user_message += (
            "\n\nNote: the BA (Hons) Business Management brochure gives two entry routes - "
            "'Foundation Level / Year 1' and 'Direct Entry to Level 4' - each with its own "
            "requirements. If asked about entry requirements, give both. In this programme's study "
            "plan Level 4 is Year 2 (Year 1 is the Foundation year, Level S), not the fourth year."
        )
    # Dual Award fee questions: the programme's own fee-table rows, repeated
    # right after the question. With only the fee chunk mid-context, the LLB
    # answer gave the first-year band alone in 3 of 5 runs and claimed it
    # applied to every year in 2 (0 of 5 complete).
    for name, rows in dual_award_fee_rows(search_query).items():
        user_message += (
            f"\n\nNote: these are the {name} rows of ASU's official fee table:\n"
            + "\n".join(f"- {row}" for row in rows)
            + "\nIf asked about this programme's fees, give BOTH year bands - the first-year total "
            "and the Years 2, 3 and 4 total - each with its own scholarship tiers, copying every "
            "figure exactly. The first-year figure does not apply to Years 2-4. The first year is "
            "the Foundation year (Level S); Years 2, 3 and 4 are Levels 4, 5 and 6. Do not add the "
            "years up into a total for the degree."
        )
    for label, lines, has_annual_total, not_from in programme_fee_lines(search_query):
        note = (f"\n\nNote: these are the only fee figures ASU's documents give for the {label}:\n"
                + "\n".join(f"- {line}" for line in lines) + "\n")
        if has_annual_total:
            note += ("Quote the per-annum figure and scholarship tiers exactly as written. Do not multiply "
                     "or add them into a total for several years or the whole degree.")
            # a programme's own fee page: give all of it - asked "How much does
            # the Master in Law cost?", answers gave only the yearly total
            # (3 of 3), dropping the per-credit-hour rate and the 250 BD
            # registration fee
            if any(" fee page: " in line for line in lines):
                note += (" Give every figure on the page: the fee per credit hour, the per-semester and "
                         "per-year fees, any registration fee, the scholarships (or that none are listed) "
                         "and the summer-term terms.")
            # the page has no (visible) summer line, so the fee table's note for
            # all Master programmes was attached - asked about summer fees, the
            # Master in International Relations answer still said "no summer
            # fee is listed on the page" (3 of 3)
            if any(line.startswith("ASU fee table note (all Master programmes)") for line in lines):
                note += (" The programme's own page shows no summer-term figures, but the fee table's note "
                         "for ALL Master programmes (listed above) applies to it: give those summer terms "
                         "(144.2 BD per credit hour, at most 6 credit hours, plus a 125 BD registration fee) "
                         "when summer fees are asked about.")
        else:
            note += ("The documents give no yearly or total fee for this programme - only the fee per credit "
                     "hour and the number of credit hours. Say that, and do not multiply them into a yearly "
                     "or degree total.")
        if not_from:
            note += f" Do not use figures from {not_from}."
        # "With a 15 BD scholarship" (CS, 3 of 9) / "a 10 BD % scholarship"
        # (Master CS) - the model put BD on a percentage
        note += " Write scholarship rates as percentages (e.g. 20%), never with BD."
        user_message += note
    # TOEFL: the Student Handbook's general rule for "any of the master's
    # programmes" is 450, but the Master in Business Analytics' and Master in
    # CS's own brochures say 500 - the Handbook (university-wide, never
    # demoted) sat in the context and one answer gave 450 (1 of 3).
    if re.search(r"\b(?:toefl|english|entry|admission|admit|requirements?|eligib\w*|apply)\b", search_query, re.I):
        for name, trigger in (("Master in Business Analytics", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+business\s+analytics\b"),
                              ("Master in Computer Science", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+computer\s+science\b")):
            if re.search(trigger, search_query, re.I):
                user_message += (
                    f"\n\nNote: the {name}'s own brochure requires a TOEFL score of 500 (or the University's "
                    "English placement test). The Student Handbook's general rule for master's programmes says "
                    f"450 - give 500 as the {name}'s requirement; you may mention that the Handbook's general "
                    "rule says 450."
                )
    # The Bachelor CS tracks (Cyber Security, AI) aren't in any fee document.
    # With no note, an AI-track fee question took the fee table's MASTER in
    # Computer Science row as its fees (144.2 BD, 2,595.6 BD, 36 credit hours -
    # 2 of 2), once the Master documents were added. Not for a Master question:
    # the Master also has AI and Cyber Security specialisations.
    if is_fee_question and not re.search(r"\bmaster", search_query, re.I) \
            and re.search(r"\bcyber[\s-]?security\b|\bai[\s-]track\b|\bartificial\s+intelligence\s+track\b", search_query, re.I):
        user_message += (
            "\n\nNote: the fee documents do not list the BS Computer Science tracks (Cyber Security, AI) "
            "separately. Say that this track's fees are not listed in the available documents and suggest "
            "contacting ASU. Do not quote the Master in Computer Science's figures (144.2 BD per credit "
            "hour, 2,595.6 BD per year, 36 credit hours) - they belong to the Master's degree, not to a "
            "Bachelor track." + (" Answer in Arabic." if ARABIC_CHARS.search(question) else " Answer in English.")
        )
    # Modules with no description anywhere (BA (Hons) Business Management,
    # BEng (Hons) Civil Engineering, part of BEng (Hons) Mechanical
    # Engineering): a module asked about gets "not described - don't infer
    # from the title".
    undescribed = undescribed_modules(retrieval_question, programme_text=search_query)
    for programme in sorted({p for p, _, _ in undescribed}):
        names = ", ".join(f"{code} ({title})" for p, code, title in undescribed if p == programme)
        user_message += (
            f"\n\nNote: {names} is a module of the {programme}. The available documents have no "
            "description of this module - only its title, code, level, credits and place in the "
            "study plan. If asked what the module is about or covers, say clearly that its content "
            "is not described in the available material (you may give its code, level, credits and "
            "year/semester). Do not infer its content from its title, from the programme brochure's "
            "general aims, or from similarly named courses in other programmes."
        )
        warning = programme_module_warning(programme)
        if warning:
            user_message += " " + warning
    # Old-curriculum modules a BEng descriptor document still describes
    # (Project ASU_6_PRO, Mathematics 1, ...): the description is real, but
    # the module isn't in that programme's current plan.
    outdated = outdated_modules_asked(retrieval_question, programme_text=search_query)
    for programme in sorted({p for p, _, _ in outdated}):
        names = ", ".join(f"{title} ({code})" for p, code, title in outdated if p == programme)
        user_message += (
            f"\n\nNote: {names} is described in the {programme} module descriptor document, but it "
            "is NOT in that programme's current study plan. If you give its description, say clearly "
            "that this module is not in the current study plan."
        )

    # include recent conversation turns so the model keeps track of what's
    # being discussed too, not just the retrieval step - sanitized to
    # role/content only, since history messages may carry extra keys (like
    # "sources") that the API doesn't expect
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-6:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": user_message})

    # gpt-oss-20b is a reasoning model: on some questions (short/odd
    # follow-ups like "mention the weekend dates only" have triggered this in
    # practice) it can spend its whole token budget "thinking" and the final
    # answer field comes back empty or None - st.write(None/"") then renders
    # as a totally blank bubble with no indication anything went wrong.
    # reasoning_effort="low" leaves more of the budget for the actual answer
    # (this is a context-grounded lookup, not a task that needs heavy
    # reasoning, so low effort costs nothing in quality) and is used as the
    # default for exactly that reason; if it still comes back empty, one
    # retry at the default effort is tried before giving up and saying so
    # explicitly instead of showing nothing.
    answer = _complete(client, messages, temperature=0.2, reasoning_effort="low")
    if not answer:
        answer = _complete(client, messages, temperature=0.2)
    if not answer:
        answer = (
            "Sorry, I wasn't able to put together an answer to that one - could "
            "you try rephrasing the question?"
        )
    else:
        answer = _fix_answer_language(answer, messages, question, client)
        answer = _fix_invented_amounts(answer, messages, user_message, client)
        answer = _fix_invented_codes_and_hours(answer, messages, user_message, client)
        answer = _fix_foreign_countries(answer, messages, user_message, client)
        answer = _fix_percent_units(answer)
        answer = _fix_decimal_commas(answer, question)
        answer = _state_code_ownership(answer, retrieval_question, question)
    # de-duplicate by (source, page) - multiple chunks can come from the same
    # page, but there's no need to list that page twice in the citations
    seen = set()
    sources = []
    for c in chunks[:MAX_CONTEXT_CHUNKS]:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append(key)
    return answer, sources, updated_topic, debug


def main():
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found. Create a .env file in this folder with:")
        print("  GROQ_API_KEY=your_key_here")
        sys.exit(1)

    client = Groq(api_key=api_key)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer, sources, _, _ = ask(question, client)
        print(answer)
        print("\nSources:")
        for source, page in sources:
            print(f"  - {source} (page {page})")
        return

    print("AskASU chat. Type a question, or 'quit' to exit.\n")
    history = []
    current_topic = ""
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue
        answer, sources, current_topic, debug = ask(question, client, history=history, current_topic=current_topic)
        if os.environ.get("ASKASU_DEBUG"):
            print(f"[debug] topic: {debug['topic_before']!r} -> {debug['topic_after']!r}")
            print(f"[debug] retrieval question: {debug['retrieval_question']!r}")
            print(f"[debug] chunks: {debug['chunks']}")
        print(f"\nAskASU: {answer}")
        print("Sources:", ", ".join(f"{s} (p.{p})" for s, p in sources))
        print()
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
