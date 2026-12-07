"""Shared retrieval logic for AskASU: exact course-code matching plus
semantic search over a local numpy-based vector store. Used by both
query.py (manual testing) and chat.py (the LLM answer layer).

Note: this does NOT use chromadb. chromadb pulls in grpcio (for an
OpenTelemetry exporter it imports unconditionally at import time), and on
locked-down/managed machines that native DLL can get blocked by Windows
Application Control policy, crashing the whole script before it even runs.
fastembed + plain numpy cosine similarity does the same job with zero
grpc/telemetry dependencies.
"""

import re
import json
import numpy as np
from fastembed import TextEmbedding

CHUNKS_PATH = "data/chunks/chunks.jsonl"
VECTOR_DIR = "data/vector_store"
EMBEDDINGS_PATH = f"{VECTOR_DIR}/embeddings.npy"
METADATA_PATH = f"{VECTOR_DIR}/metadata.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Matches course codes like "CSC 437", "CSC437", "ENG 111"
CODE_PATTERN = re.compile(r"\b([A-Z]{2,4})\s?-?\s?(\d{3,4})\b")

# PhD / doctorate, singular or plural. Every PhD regex used to be singular
# ("\bphd\b"), so "what phds are available to take" named no programme and
# got whichever PhD chunks scored into the top 5 - one or two of the four
# (2026-12-07).
PHD_WORDS_PATTERN = r"(?:phds?|ph\.?\s?d\.?s?|doctorates?|doctoral|doctor\s+of\s+philosophy)"
PHD_WORDS = re.compile(r"\b" + PHD_WORDS_PATTERN + r"(?![a-z])", re.I)

# Matches a course-heading line like "CSC 241 - Scientific Research Methods" or
# "CSC426-Graduation Project 2". Anchored to a line start/end (via MULTILINE
# and the trailing lookahead) so it can't span across a line break and latch
# onto an unrelated mid-sentence mention of the same code elsewhere.
TITLE_PATTERN = re.compile(
    r"(?m)^[ \t]*([A-Z]{2,4})[ \t]?(\d{3,4})[ \t]*-[ \t]*([A-Z][^\n(]{2,60}?)[ \t]*(?=\n|\(|$)"
)
# Matches a course-table row like "6 | CSC 437 | Cloud computing | CSC 332 | ..."
PIPE_PATTERN = re.compile(r"\|\s*([A-Z]{2,4}\s?\d{3,4})\s*\|\s*([^|]+?)\s*\|")

# Matches a cleanly-OCR'd study-plan table row: a row number, a course code, a
# title, an optional prerequisite (another code, a literal "-", or nothing),
# then exactly three trailing numeric columns (credit, credit, NOF level) -
# e.g. "4 CSC 203 Mathematics 2 CSC 101 3 12 6" or "3 CSC 101 Mathematics 1 3
# 12 6". Anchored on those three trailing numbers so it only fires on rows
# that are intact enough to trust - a garbled OCR row (misaligned columns,
# junk characters) simply won't match rather than risk extracting a wrong
# prerequisite. This is deliberately conservative: it's meant to catch the
# well-formed Bachelor/Master study-plan tables, not force a match everywhere.
PREREQ_ROW_PATTERN = re.compile(
    r"(?m)^[ \t]*\d+[ \t]+([A-Z]{2,4}[ \t]?\d{3,4})[ \t]+(.*?)[ \t]+"
    r"(?:([A-Z]{2,4}[ \t]?\d{3,4})|-)?"
    # optional Lecture/Lab hours pair (Interior Design's tables have these two
    # extra columns before the credits, e.g. "... IND 1092 1 4 3 12 6")
    r"(?:[ \t]+(?:\d+|-)[ \t]+(?:\d+|-))?"
    r"[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]*$"
)

# Inside PREREQ_ROW_PATTERN's title group, any of these means the row's
# prerequisite column held more than the pattern can capture: a "+" joining
# several codes, a course code (the title itself never contains one), or a
# credit-hours requirement like "90 Credit Hours" / "30 Hrs".
_AMBIGUOUS_PREREQ_IN_TITLE = re.compile(r"\+|\b[A-Z]{2,4}[ \t]?\d{3,4}\b|\bCredit[ \t]+Hours?\b|\bHrs\b|\bApproval\b", re.I)
# A prerequisite that isn't (only) a course: a credit-hours threshold or a
# department approval, e.g. "90 Hrs & IND 3113", "90 Cr & GDE 335",
# "Dept. Approval".
_NON_COURSE_REQUIREMENT = re.compile(r"\bHrs\b|\bHours?\b|\bCr\b|\bApproval\b", re.I)

# Matches an explicit "(Prerequisite: CODE)" / "(Prerequisite: CODE & CODE)"
# annotation at the end of a course-description paragraph - a second,
# independent source for prerequisites, found in the "Course Description"
# sections (separate from the study-plan tables PREREQ_ROW_PATTERN reads).
# This text is plain prose, not a table, so it's far less prone to the column
# misalignment that makes the study-plan tables unreliable - and it covers
# plenty of courses (e.g. CSC 221) whose study-plan table row got cut off or
# garbled. Paired with the nearest preceding course heading in the same chunk
# by build_prereq_map(), same as TITLE_PATTERN is for build_code_glossary().
# One level of nested brackets is allowed inside: the Cyber Security track
# writes "(Prerequisite: (90 Credit Hours) & Scientific Research Methods
# (CSC342))", which a plain [^)]+ cut off at "(90 Credit Hours".
PREREQ_ANNOTATION_PATTERN = re.compile(r"\(Prerequisite:?\s*((?:[^()]|\([^()]*\))+)\)", re.I)

# Matches a study-plan semester header like "Year 1 — First Semester (15 Cr)".
SEMESTER_HEADER_PATTERN = re.compile(
    # "Year 1 — First Semester (15 Cr)"; the Cyber Security track writes
    # "(18 credit hours)" and has a "Year 3 — Summer (3 credit hours)" term;
    # the Business Analytics plan uses an en dash ("Year 1 – First"); the CS
    # Bridging plan gives no credit total at all ("Year 1 — First Semester"),
    # so the total is optional and the line must end there instead
    r"(?m)^[ \t]*Year[ \t]+(\d+)[ \t]*[—–\-]+[ \t]*(First|Second|Summer)(?:[ \t]+Semester)?[ \t]*"
    r"(?:\([ \t]*(\d+)[ \t]*(?:Cr|[Cc]redit[ \t]+[Hh]ours?)\)|[ \t]*$)"
)
# The row's OWN course code - just the first code right after the leading row
# number, before the title/prerequisite/credit columns. Deliberately looser
# than PREREQ_ROW_PATTERN (which requires the whole row to be intact) because
# here we only need to know which course the row IS, not its prerequisite -
# so a row mangled later on (like Database Systems' cut-off credit columns)
# still contributes its code.
SEMESTER_ROW_CODE_PATTERN = re.compile(r"(?m)^[ \t]*\d+[ \t]+([A-Z]{2,4}[ \t]?\d{3,4})\b")
# A codeless elective slot, e.g. "2 - University Elective (Group 1) 3 12 5".
SEMESTER_ELECTIVE_PATTERN = re.compile(
    r"(?m)^[ \t]*\d+[ \t]+-[ \t]+([A-Z][^\n]{2,60}?)[ \t]+\d+[ \t]+\d+[ \t]+\d+[ \t]*$"
)
# A semester's segment runs from its header to the next header - except the
# LAST header in a document, which has no following header to bound it and
# would otherwise swallow every unrelated section after it (course
# descriptions, elective catalogs, ...). This caps how far any segment is
# read, bounded or not: comfortably more than the ~6-row table a semester
# actually has, nowhere near enough to reach the next section.
_SEMESTER_SEGMENT_MAX_CHARS = 420
# A line that starts a different table after a study plan's semesters, e.g.
# "University Elective Courses", "Programme Elective Courses (15 Cr)",
# "Group 1 (3 Cr)", "University Compulsory Courses (21 Credit Hours)" (follows
# the Cyber Security plan).
_NEXT_TABLE_TITLE = re.compile(r"(?mi)^[ \t]*(?:[A-Za-z ]*(?:Elective|Compulsory) Courses\b|Group[ \t]+\d)")

_all_chunks_cache = None
_model_cache = None
_vector_store_cache = None  # (embeddings: np.ndarray, metadata: list[dict])
_glossary_cache = None  # {"CSC 437": "Cloud Computing", ...}
_prereq_cache = None  # {"CSC 203": "CSC 101", "CSC 101": ""} ("" = confirmed no prerequisite)
_semester_plan_cache = None  # {source: [{"year", "semester", "credit_hours", "items", "complete"}, ...]}


def _normalize_code(code):
    return re.sub(r"([A-Z]+)[ \t]?(\d{3,4})", r"\1 \2", code.strip())


def load_all_chunks():
    global _all_chunks_cache
    if _all_chunks_cache is None:
        chunks = []
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))
        _all_chunks_cache = chunks
    return _all_chunks_cache


def get_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = TextEmbedding(model_name=MODEL_NAME)
    return _model_cache


def get_vector_store():
    global _vector_store_cache
    if _vector_store_cache is None:
        try:
            embeddings = np.load(EMBEDDINGS_PATH)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{EMBEDDINGS_PATH} not found. Run `python embed_chunks.py` first."
            )
        metadata = []
        with open(METADATA_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    metadata.append(json.loads(line))
        _vector_store_cache = (embeddings, metadata)
    return _vector_store_cache


def _clean_title(title):
    # trailing "." or " -" (the Cyber Security track's headings continue on
    # one line: "CSC101 - Mathematics 1 - (Prerequisite: None)")
    title = title.strip().rstrip(".-").strip()
    # common OCR confusions for Roman numeral I/II at the end of a title
    # (e.g. "Object Oriented Programming |" -> "... I", "... Il" -> "... II")
    if title.endswith(" |"):
        title = title[:-1] + "I"
    elif title.endswith(" Il"):
        title = title[:-2] + "II"
    return title


def _is_sane_title(title):
    words = title.split()
    return 1 <= len(words) <= 8 and not title.islower()


_document_texts_cache = None


def _document_texts():
    """[{"source", "text"}] - one entry per source document, its chunks
    rejoined in order (see _rejoin_chunks). The title / prerequisite / semester
    parsers read these instead of individual chunks, because a chunk boundary
    can fall in the middle of what they need: a study-plan row ("1 IND 2097
    3D Printing &" | "3D Scanning GDE 315 ...") or a course heading in one
    chunk with its "(Prerequisite: ...)" line in the next. Retrieval itself
    still works on chunks."""
    global _document_texts_cache
    if _document_texts_cache is None:
        by_source = {}
        for chunk in load_all_chunks():
            by_source.setdefault(chunk["source"], []).append(chunk)
        _document_texts_cache = []
        for source, source_chunks in by_source.items():
            source_chunks.sort(key=lambda c: c["page"])  # stable: keeps chunk order within a page
            _document_texts_cache.append({"source": source, "text": _rejoin_chunks(source_chunks)})
    return _document_texts_cache


def build_code_glossary():
    """Scan every chunk once for 'CODE - Title' style course headings and
    table rows, building a {code: title} lookup. Used to resolve a course
    code mentioned in passing (e.g. a prerequisite) to its actual title, even
    when that course's own description chunk wasn't itself retrieved."""
    global _glossary_cache
    if _glossary_cache is not None:
        return _glossary_cache

    glossary = {}
    for chunk in _document_texts():
        text = chunk["text"]
        for m in TITLE_PATTERN.finditer(text):
            code = f"{m.group(1)} {m.group(2)}"
            title = _clean_title(m.group(3))
            if _is_sane_title(title) and code not in glossary:
                glossary[code] = title
        for m in PIPE_PATTERN.finditer(text):
            code = re.sub(r"([A-Z]+)\s?(\d{3,4})", r"\1 \2", m.group(1).strip())
            title = m.group(2).strip()
            if re.match(r"^\d+$", title):
                continue
            title = _clean_title(title)
            if _is_sane_title(title) and code not in glossary:
                glossary[code] = title

    # Last resort: the title column of an intact study-plan row. Some courses
    # have no "CODE - Title" description anywhere in the corpus - 12 in the
    # Accounting programme alone (ACC 221, ACC 202, BA 211, BA 303, ...) - and
    # without a title here the model was observed inventing one, e.g. calling
    # ACC 221 (Cost Accounting) "Managerial Accounting" in an Arabic answer,
    # and giving BA 303 the title of the row above it. Lowest priority: it
    # never overrides a title found by the two patterns above.
    for chunk in _document_texts():
        for m in PREREQ_ROW_PATTERN.finditer(chunk["text"]):
            code = _normalize_code(m.group(1))
            title = _clean_title(m.group(2))
            if code in glossary:
                continue
            if _AMBIGUOUS_PREREQ_IN_TITLE.search(title):
                # part of a multi-part prerequisite is in the title group
                # ("Machine Learning MIS345 + STA301"): keep the text before
                # the prerequisite column. Skipping the row left MIS 442 with
                # no title at all, and the model then miscounted the semester
                # list it sat in.
                start = _PREREQ_COLUMN_START.search(title)
                title = title[:start.start()].strip() if start else ""
                if not title or _AMBIGUOUS_PREREQ_IN_TITLE.search(title):
                    continue
            if re.search(r"[/>]|\bscore\b", title, re.I):
                # the prerequisite column leaked into the title: "ENG111
                # Upper-Intermediate English Oxford test score > 50 /ENG098"
                # gave ENG 111 the title "... Oxford test score > 50 /"
                continue
            if _is_sane_title(title):
                glossary[code] = title

    # The MBA's study plan titles are canonical for its own codes (as for the
    # HR track's BA433): its descriptions call BA603 "Data Driven Decision
    # Making" (plan: "Data Analytics and Decision Making") and BA631 "Human
    # Resource Management" (plan: "Human Resources Management"). The plan
    # transcription's rows also give the description's wording.
    # (Same for the Master in Business Analytics, whose dash-less "MBA601
    # Foundations..." headings give the glossary nothing.)
    for doc in _document_texts():
        if doc["source"].startswith(("Master-in-Business-Administration-Study-Plan",
                                     "Master-in-Business-Analytics-Study-Plan")):
            for m in re.finditer(r"(?m)^(?:Elective|Year \d, Semester \d(?: \([^)]*\))?): ([A-Z]{2,3})(\d{3}) "
                                 r"([^\n(]+?)(?= - | \(|$)", doc["text"]):
                glossary[f"{m.group(1)} {m.group(2)}"] = m.group(3).strip()
    # The Master in Human Resources Management's plan (a transcription) uses
    # mostly different codes from its course descriptions (an unresolved ASU
    # inconsistency, ingested as given): its plan-only codes (HR632, HR645,
    # HR692, HR698, HR697, HR646, HR647) get their plan titles - gaps only,
    # never overwriting a title from a description.
    for doc in _document_texts():
        if doc["source"].startswith("Master-in-Human-Resources-Management-3"):
            for m in re.finditer(r"(?m)^(?:Elective|Year \d, Semester \d(?: \([^)]*\))?): ([A-Z]{2,3})(\d{3}) "
                                 r"([^\n(]+?)(?= - | \(|$)", doc["text"]):
                glossary.setdefault(f"{m.group(1)} {m.group(2)}", m.group(3).strip())

    _glossary_cache = glossary
    return glossary


def get_relevant_glossary(question, chunks):
    """Given the question and the retrieved chunks, find every course code
    mentioned anywhere in them and resolve it to a title where possible."""
    glossary = build_code_glossary()
    mentioned_codes = set(f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(question.upper()))
    for chunk in chunks:
        mentioned_codes.update(f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(chunk["text"].upper()))

    return {code: glossary[code] for code in mentioned_codes if code in glossary}


# Where a study-plan row's prerequisite column starts: a course code, a
# credit-hours rule, or a department approval.
_PREREQ_COLUMN_START = re.compile(
    r"\b[A-Z]{2,4}[ \t]?\d{3,4}\b|\b\d+[ \t]*(?i:credit[ \t]+hours?|hrs|cr\.?h|cr)\b|(?i:\bdept\.?[ \t]*approval\b)"
)
# Everything a clean prerequisite column may contain.
_PREREQ_COLUMN_FULL = re.compile(
    r"(?:[A-Z]{2,4}[ \t]?\d{3,4}|\d+[ \t]*(?i:credit[ \t]+hours?|hrs|cr\.?h|cr)\b|(?i:dept\.?[ \t]*approval)|[ \t+&,]|\band\b)+"
)


def _split_row_prereq(region, own_code):
    """Split "<title> <prerequisite column>" from a study-plan row, e.g.
    "Machine Learning MIS345 + STA301" -> "MIS 345 & STA 301", or
    "Internship (Accounting) 90 Credit Hours" -> "90 Credit Hours". Returns
    None when the split isn't clean - e.g. an alternative like "Oxford test
    score > 50 / ENG098", where taking just the code would drop the rest."""
    start = _PREREQ_COLUMN_START.search(region)
    if not start:
        return None
    title, column = region[:start.start()].strip(), region[start.start():].strip()
    if not title or re.search(r"[/>]|\bor\b|score", title, re.I) or not _PREREQ_COLUMN_FULL.fullmatch(column):
        return None
    if re.search(r"[+&,]\s*$", column):
        # ends mid-list - the cell is cut off in the source (HR track's
        # "BA102 +"); recording just "BA 102" would silently drop a requirement
        return None
    codes = [_normalize_code(c) for c in re.findall(r"[A-Z]{2,4}[ \t]?\d{3,4}", column)]
    if own_code in codes:
        return None  # a course can't be its own prerequisite: misaligned row
    if re.fullmatch(r"(?:[A-Z]{2,4}[ \t]?\d{3,4}|[ \t+&,]|\band\b)+", column):
        return " & ".join(codes)
    return _tidy_prereq(column)


def _prereqs_from_tables():
    """{code: prereq_code_or_""} from intact study-plan table rows (see
    PREREQ_ROW_PATTERN). "" means the row was clearly parsed and its
    prerequisite column was empty - a confirmed "no prerequisite", not an
    unknown. A garbled/misaligned row (like Database Systems' cut-off row in
    the Year 2 table) just won't match, rather than risk extracting a wrong
    prerequisite from it."""
    prereqs = {}  # {(code, programme label): prereq}
    for chunk in _document_texts():
        programme = _program_label(chunk["source"])
        for m in PREREQ_ROW_PATTERN.finditer(chunk["text"]):
            code = _normalize_code(m.group(1))
            prereq = _normalize_code(m.group(3)) if m.group(3) else ""
            if _AMBIGUOUS_PREREQ_IN_TITLE.search(m.group(2)):
                # The "title" group swallowed part of a prerequisite this
                # pattern can't represent on its own - several codes
                # ("ENG102+ACC102+ CS104", where only the last would be
                # captured) or a non-course rule ("90 Credit Hours", which
                # would otherwise read as a confirmed "no prerequisite").
                # Split the title from the prerequisite column instead; if
                # that isn't clean, skip the row (the description
                # annotations or the raw table text cover it).
                prereq = _split_row_prereq(f"{m.group(2)} {m.group(3) or ''}".strip(), code)
                if prereq is None:
                    continue
            if code == prereq:
                # a course can't be its own prerequisite - this means the row
                # didn't actually line up the way the pattern assumed, so
                # skip it rather than record something we know is wrong
                continue
            if (code, programme) not in prereqs:
                prereqs[(code, programme)] = prereq
    return prereqs


def _prereqs_from_descriptions():
    """{code: "CODE" or "CODE & CODE"} from "(Prerequisite: ...)" annotations
    in the Course Description sections, paired with the nearest preceding
    "CODE - Title" heading in the same chunk. This is the source that catches
    Database Systems (CSC 221) and everything else whose study-plan table row
    didn't survive OCR intact - it's plain-prose text labeled "Prerequisite:"
    rather than a table column, so there's nothing to misalign."""
    prereqs = {}  # {(code, programme label): prereq}
    for chunk in _document_texts():
        text = chunk["text"]
        programme = _program_label(chunk["source"])
        headings = list(TITLE_PATTERN.finditer(text))
        for i, h in enumerate(headings):
            start = h.end()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            ann = PREREQ_ANNOTATION_PATTERN.search(text[start:end])
            if not ann:
                continue
            code = _normalize_code(f"{h.group(1)} {h.group(2)}")
            prereq_codes = [
                _normalize_code(f"{cm.group(1)} {cm.group(2)}")
                for cm in CODE_PATTERN.finditer(ann.group(1))
            ]
            prereq_codes = [p for p in prereq_codes if p != code]
            key = (code, programme)
            if key in prereqs:
                continue
            if _NON_COURSE_REQUIREMENT.search(ann.group(1)):
                # e.g. "90 Hrs & IND 3113" or "Dept. Approval": keeping only
                # the course codes would silently drop the rest ("IND 3113"),
                # or record nothing at all, so the stated requirement is kept
                # as written. (For "(Prerequisites: ...)" the annotation
                # pattern's group starts with the leftover "s:", hence the
                # first substitution.)
                stated = re.sub(r"^s?\s*:\s*-?\s*", "", ann.group(1))  # also a stray leading "-" ("- Dept Approval")
                prereqs[key] = re.sub(r"\s+", " ", stated).strip()
            elif prereq_codes:
                prereqs[key] = " & ".join(prereq_codes)
    return prereqs


def _prereq_key(text):
    """Order- and format-insensitive form of a prerequisite, so the same
    requirement written differently by two programmes ("ENG 102 & BA 101 &
    CS 104" vs "BA101 + CS104+ ENG102") isn't reported as a difference."""
    parts = re.split(r"\s*(?:[+&,]|\band\b)\s*", _tidy_prereq(text).lower())
    return tuple(sorted(p.strip() for p in parts if p.strip()))


def _tidy_prereq(text):
    """'CSC321&90 credit hours' -> 'CSC 321 & 90 credit hours' (display only)."""
    text = re.sub(r"\b([A-Z]{2,4})[ \t]?(\d{3,4})\b", r"\1 \2", text)
    text = re.sub(r"[ \t]*([&+])[ \t]*", r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_prereq_map():
    """Combine both deterministic prerequisite sources into one {code:
    prereq_or_""} lookup. Built this way instead of leaving prerequisite
    lookup to the LLM reading raw OCR text at answer time, because that text
    is noisy enough that the model has been observed inventing a
    self-referential prerequisite, missing a real one, and reporting "no
    prerequisite" for a course whose row was simply cut off - three different
    wrong answers from three different turns reading the same messy tables.
    A regex either matches cleanly or it doesn't, so this is deterministic
    where the LLM was not. The description-annotation source takes priority
    on conflict since it's unambiguous prose rather than a table column, and
    it also covers courses the study-plan tables don't resolve cleanly at
    all; the table source still contributes confirmed "no prerequisite"
    entries the description text never asserts either way."""
    global _prereq_cache
    if _prereq_cache is not None:
        return _prereq_cache

    # Both sources are kept per (code, programme): the same code can belong
    # to more than one programme with a DIFFERENT prerequisite in each -
    # IND 4053 Design Collaboration needs IND 3114 in Interior Design but
    # GDE 339 in Graphic Design. Keyed by code alone, one programme's answer
    # silently overwrote the other's.
    per_programme = _prereqs_from_tables()
    per_programme.update(_prereqs_from_descriptions())

    by_code = {}
    for (code, programme), prereq in per_programme.items():
        by_code.setdefault(code, {})[programme] = prereq

    global _prereq_versions_cache
    prereqs, versions = {}, {}
    for code, values in by_code.items():
        if len({_prereq_key(v) for v in values.values()}) == 1:
            prereqs[code] = next(iter(values.values()))
        else:
            # programmes disagree: give the model every version, labelled,
            # so it answers for the programme actually being asked about
            versions[code] = values
            prereqs[code] = _format_differing(values)
    _prereq_cache = prereqs
    _prereq_versions_cache = versions
    return prereqs


_prereq_versions_cache = None  # {code: {programme label: prereq}} - only codes whose programmes disagree


def _format_differing(values):
    # Formatted to be hard to skim past: a bare "A (in X) / B (in Y)" was
    # answered with just one version when the question named no programme
    # (CSC 441, where most retrieved text came from one of the programmes).
    return "DIFFERS BY PROGRAMME - " + "; ".join(
        f"in {programme}: {_tidy_prereq(prereq) or 'none'}" for programme, prereq in sorted(values.items())
    )


def get_relevant_prereqs(question, chunks, programme_text=""):
    """Given the question and the retrieved chunks, find every course code
    mentioned anywhere in them and resolve its prerequisite deterministically,
    where the table row was intact enough to parse with confidence.

    For a code whose prerequisite differs by programme, if `programme_text`
    (the question plus the conversation topic) names programmes, only those
    programmes' versions are kept - and if they agree, it's given as a plain
    prerequisite. Otherwise an irrelevant disagreement leaks into the answer:
    asked to compare CSC 351 in the AI and Cyber Security tracks (identical in
    both), the model saw "CSC 215 ... DIFFERS BY PROGRAMME" (which only
    differs in the GENERAL programme) and invented a difference for CSC 351."""
    prereq_map = build_prereq_map()
    mentioned_codes = set(f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(question.upper()))
    for chunk in chunks:
        mentioned_codes.update(f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(chunk["text"].upper()))

    named = named_programme_labels(f"{programme_text} {question}")
    result = {}
    for code in mentioned_codes:
        if code not in prereq_map:
            continue
        values = (_prereq_versions_cache or {}).get(code)
        relevant = {label: v for label, v in values.items() if label in named} if values else None
        if relevant:
            same = len({_prereq_key(v) for v in relevant.values()}) == 1
            result[code] = _tidy_prereq(next(iter(relevant.values()))) if same else _format_differing(relevant)
        else:
            result[code] = prereq_map[code]
    return result


# The three trailing numeric columns of a study-plan row: ASU credit, NQF
# credit, NQF level ("... 3 12 6", or "... 6 24 8" for a 6-credit studio).
_ROW_CREDIT_COLUMNS = re.compile(r"[ \t](\d{1,2})[ \t]+\d+[ \t]+\d+[ \t]*$")


def _row_credit(segment, row_start):
    """ASU credit hours of the study-plan row starting at `row_start`.

    Most courses are 3 credits, but not all - Interior Design's Studio 5
    (IND 4115) and Graduation Project (IND 4116) are 6 each - so the value is
    read from the row's own credit column. Falls back to 3 when the row's
    trailing columns didn't survive extraction, the same assumption every
    programme relied on before credits were read per row."""
    line_end = segment.find("\n", row_start)
    line = segment[row_start:line_end if line_end != -1 else len(segment)]
    m = _ROW_CREDIT_COLUMNS.search(line)
    credit = int(m.group(1)) if m else 3
    return credit if 1 <= credit <= 12 else 3


def _clean_elective_title(title):
    """'University Elective ( Group 1) - 3 0' -> 'University Elective ( Group 1)':
    drop the prerequisite dash and Lec/Lab columns the elective-row pattern's
    title group swallows when a table has those extra columns."""
    return re.sub(r"(?:[ \t]+(?:-|\d+))+$", "", title.strip())


_CHUNK_OVERLAP = 150  # must match build_chunks.CHUNK_OVERLAP


def _rejoin_chunks(chunks):
    """Rebuild a document's text from its (page-sorted) chunks, undoing the
    two kinds of boundary build_chunks.py creates within a page:

    - between paragraphs: the next chunk starts with the previous chunk's
      last _CHUNK_OVERLAP characters, then a paragraph break. That repeated
      tail is dropped, and the rest joined back on with the paragraph break.
    - inside a paragraph too long for one chunk: a cut at a SPACE with no
      overlap (a study-plan page is often one long paragraph). Rejoined with
      that space - a newline there once split the Accounting row "1 ACC231
      Taxation Accounting ..." into "1" / "ACC231 ...".

    Different pages are joined with a newline. (An earlier version detected
    the overlap wrongly - comparing against only the last 40 characters - so
    it kept every repeated tail and glued it on with a space; parsers that
    pair a course heading with the text after it then shifted by one.)"""
    if not chunks:
        return ""
    parts = [chunks[0]["text"]]
    for prev, chunk in zip(chunks, chunks[1:]):
        text = chunk["text"]
        if chunk["page"] != prev["page"]:
            parts.append("\n" + text)
            continue
        tail = prev["text"][-_CHUNK_OVERLAP:].lstrip()
        if tail and text.startswith(tail):
            parts.append("\n\n" + text[len(tail):].lstrip())
        else:
            parts.append(" " + text)
    return "".join(parts)


def build_semester_plan():
    """Scan each source document once for "Year N — First/Second Semester (M
    Cr)" headers and, for each one, the course codes (and codeless elective
    slots) that follow it before the next header - building {source:
    [{"year", "semester", "credit_hours", "items", "complete"}, ...]}.

    This exists because asking the LLM to work out "which courses belong to
    this semester" by reading the raw study-plan table itself has produced
    answers that recommend courses whose prerequisites were never assigned to
    an earlier semester, and course loads well under a normal full-time
    schedule - the model was improvising its own "good courses to start
    with" list instead of reporting the program's actual, already-sequenced
    semester assignment. A regex against the table's own row numbers and
    headers doesn't have that failure mode.

    `credit_hours` is the semester's declared total from its own header, used
    only to flag coverage - `complete` is True when the number of items found
    (at 3 credit hours each, the uniform course weight in this corpus)
    accounts for that whole total, and False when the table was too garbled
    to recover some of it (e.g. a semester with a row cut off mid-OCR), so
    the reference block built from this never claims a partial list is the
    whole semester.
    """
    global _semester_plan_cache
    if _semester_plan_cache is not None:
        return _semester_plan_cache

    by_source = {}
    for chunk in load_all_chunks():
        by_source.setdefault(chunk["source"], []).append(chunk)

    plans = {}
    for source, source_chunks in by_source.items():
        source_chunks.sort(key=lambda c: c["page"])
        text = _rejoin_chunks(source_chunks)
        headers = list(SEMESTER_HEADER_PATTERN.finditer(text))
        if not headers:
            continue

        semesters = []
        for i, h in enumerate(headers):
            start = h.end()
            natural_end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            end = min(natural_end, start + _SEMESTER_SEGMENT_MAX_CHARS)
            segment = text[start:end]
            # The last semester has no following header, and in Interior
            # Design's plan the University Elective list comes right after it
            # - so its rows ("1 ISL 101 Islamic Culture ...") were read as
            # part of Year 4 Second Semester. Stop at that next table's title.
            next_table = _NEXT_TABLE_TITLE.search(segment)
            if next_table:
                segment = segment[:next_table.start()]

            positioned_items = [
                (m.start(), _normalize_code(m.group(1)), _row_credit(segment, m.start()))
                for m in SEMESTER_ROW_CODE_PATTERN.finditer(segment)
            ]
            positioned_items += [
                (m.start(), f"[elective: {_clean_elective_title(m.group(1))}]", _row_credit(segment, m.start()))
                for m in SEMESTER_ELECTIVE_PATTERN.finditer(segment)
            ]
            positioned_items.sort()
            items = [item for _, item, _ in positioned_items]
            credits = [credit for _, _, credit in positioned_items]
            if not items:
                continue

            if h.group(3):
                credit_hours = int(h.group(3))
                complete = sum(credits) >= credit_hours
            else:
                # no declared total to check against (CS Bridging plan): the
                # total is what the rows add up to
                credit_hours = sum(credits)
                complete = True
            semesters.append({
                "year": int(h.group(1)),
                "semester": h.group(2),
                "credit_hours": credit_hours,
                "items": items,
                "credits": credits,
                "complete": complete,
            })

        if semesters:
            plans[source] = semesters

    _semester_plan_cache = plans
    return plans


def get_relevant_semester_plan(chunks):
    """Return the full semester-by-semester plan for every source document
    represented in `chunks`. Unlike the glossary/prerequisite lookups, this
    isn't filtered down to codes mentioned in the question - the model needs
    to see the whole program's structure to pick out the right year/semester
    itself (including resolving something like "second semester" relative to
    whatever year the conversation already established)."""
    plans = build_semester_plan()
    sources = {c["source"] for c in chunks}
    return {source: plans[source] for source in sources if source in plans}


def _program_label(source):
    """Turn a source filename into the human program name it belongs to,
    stripping the page-range/part suffix that varies between files of the
    same program (e.g. "Bachelor-Computer-Science-3-6.pdf" and
    "...-7-20.pdf" are both "Bachelor Computer Science")."""
    for prefix, label in _PROGRAM_LABEL_OVERRIDES.items():
        if source.startswith(prefix):
            return label
    base = re.sub(r"\.pdf$", "", source, flags=re.I)
    base = re.sub(r"[-]?\d+(?:-\d+)?$", "", base)
    return base.replace("-", " ").replace("_", " ").strip()


# Files that don't follow the "<Programme>-<pages>.pdf" naming, so the
# generic rule above can't find the programme name. The Cyber Security
# track's files end in -Brochure / -Study-Plan / -Description, which would
# otherwise make them look like three different programmes (and their
# prerequisites "disagree" with each other). Every word of a label must
# appear in the question for its semester plan to be attached.
_PROGRAM_LABEL_OVERRIDES = {
    "BS-CS-cyber-security-track": "Bachelor of Computer Science Cyber Security",
    # "AI Track", not "Artificial Intelligence": CSC 351 Artificial
    # Intelligence is a course in BOTH tracks, so the course name must not
    # select the AI track's plan.
    "BS-in-Computer-science-AI-track": "Bachelor of Computer Science AI Track",
    "Business-Analytics-Track": "Bachelor of Business Administration Business Analytics Track",
    "Human-Resources-Track": "Bachelor of Business Administration Human Resources Track",
    # the LLB's -Brochure / -Study-Plan / -Descriptors files (which replaced
    # the single LLB-Hons-Law-.pdf) keep that file's label
    "LLB-Hons-Law": "LLB Hons Law",
    # the brochure is "-1-2-1": the generic rule strips only "2-1" and gave
    # "Bachelor in Law AR 1" - a different "programme" from its own -3-4 /
    # -5-13 files, so _demote_other_programmes pushed the Bachelor in Law's
    # entry requirements out of every Bachelor in Law question and the bot
    # answered with the LLB's 60% + IELTS 4.5 (2026-12-05 evaluation, Q3 -
    # the failure the programme-family rerank had fixed, undone by the label)
    "Bachelor-in-Law-AR": "Bachelor in Law AR",
    # -Brochure / -Study-Plan; "Managment" [sic] is ASU's own filename spelling
    "BA-Hons-Business-Managment": "BA Hons Business Management",
    "BEng-Hons-Civil-Engineering": "BEng Hons Civil Engineering",
    "BEng-Hons-Mechanical-Engineering": "BEng Hons Mechanical Engineering",
    "BEng-Hons-Architactural-Engineering": "BEng Hons Architectural Engineering",
    "BEng-Hons-Electrical-and-Electronic-Engineering": "BEng Hons Electrical and Electronic Engineering",
    # Civil-Engineering-Bridging01 / -3-4 / -1-5-8: the generic rule would cut
    # "-1-5-8" down to "...-Bridging-1"
    "Civil-Engineering-Bridging": "BEng Hons Civil Engineering Bridging",
    "PHD-in-Business-Administration": "PhD in Business Administration",
    "PhD-in-Accounting": "PhD in Accounting",
    "PhD-in-Public-Law": "PhD in Public Law",
    "PhD-in-Private-Law": "PhD in Private Law",
    "PhD-Programme-Fees": "PhD Programme Fees",
    # the Bridging Programme's own fee page - same label as its other files
    "Bachelor-Computer-Science-Bridging-Fees": "Bachelor Computer Science Bridging",
    "Master-Computer-Science-Fees": "Master Computer Science",
    # Master in Law (added 2026-12-05): -Brochure, -4-8 and -Course-Descriptions
    # (the last two are the same Course Description content)
    "Master-in-Law": "Master in Law",
    "Master-in-Business-Administration": "Master in Business Administration",
    "Master-in-Business-Analytics": "Master in Business Analytics",
    "Master-in-International-Relations": "Master in International Relations",
    "Master-in-Commercial-Law": "Master in Commercial Law",
    "Master-of-Accounting-and-Finance": "Master of Accounting and Finance",
    # Master in Political Science (added 2026-12-05): -1-2 brochure ("Master
    # of Political Science"), -3 plan, -4-7 descriptions, -Fees website page
    "Master-of-Political-Science": "Master in Political Science",
    "Master-in-Human-Resources-Management": "Master in Human Resources Management",
    "Mechanical-Engineering-Bridging": "BEng Hons Mechanical Engineering Bridging",
    "Architectural-Engineering-Bridging": "BEng Hons Architectural Engineering Bridging",
    "Electrical-Electronic-Engineering-Bridging": "BEng Hons Electrical and Electronic Engineering Bridging",
}


_SEMESTER_PLAN_STOPWORDS = {"in", "of", "the", "and"}


def get_semester_plan_for_text(text):
    """Return the full semester-by-semester plan for whichever program(s)
    `text` names outright, independent of which chunks semantic search
    happened to retrieve.

    get_relevant_semester_plan() above only has data to offer when the
    study-plan chunk itself made it into the retrieved set - but that's an
    embedding-similarity roll of the dice for a question like "what courses
    should I take my first year", which doesn't semantically resemble a
    table of course codes nearly as much as it resembles the prose in a
    course description or an advising FAQ. The program name, by contrast, is
    reliably present: condense_question() is already instructed to spell out
    "Bachelor of Computer Science" / "Master of Computer Science" etc. in the
    topic, and chat.ask() prepends that topic to the text searched on. So
    this checks that text directly against each program's own name instead
    of hoping the right chunk surfaced - a program is only matched when every
    significant word of its name (minus "in"/"of"/"the"/"and") appears in the
    text, so an unqualified, ambiguous mention like bare "computer science" -
    with neither "bachelor" nor "master" - matches nothing, same as leaving
    it to chunk retrieval would."""
    plans = build_semester_plan()
    lowered = text.lower()
    matched = {}
    for source, semesters in plans.items():
        label_words = [w for w in _program_label(source).lower().split() if w not in _SEMESTER_PLAN_STOPWORDS]
        # whole words: a short label word like "ai" occurs inside "certain",
        # "maintain", ... (and "law" inside "lawyer")
        if label_words and all(re.search(r"\b" + re.escape(w) + r"\b", lowered) for w in label_words):
            matched[source] = semesters
    # A question about the "Bachelor of Computer Science Cyber Security" track
    # also contains every word of the general "Bachelor Computer Science"
    # label; when one matched programme's name is a strict subset of
    # another's, the less specific one is dropped so the model gets only the
    # plan that was actually asked about.
    words = {s: {w for w in _program_label(s).lower().split() if w not in _SEMESTER_PLAN_STOPWORDS} for s in matched}
    matched = {s: v for s, v in matched.items() if not any(words[s] < words[o] for o in matched)}

    # A track named only by its keyword ("the Business Analytics track",
    # "the cyber security track") doesn't contain every word of its full
    # label, so the all-words rule above missed it - "What courses are in Year
    # 3 First Semester of the Business Analytics track?" got no plan at all.
    # The reranking keywords identify it; a specific (promote) match also
    # replaces the general programme's plan in the same family.
    detected = _detect_program_prefix(text)
    if detected and detected[2]:
        prefixes, family, _ = detected
        named = {s: v for s, v in plans.items() if _family_member(s, family) in prefixes}
        if named:
            matched = {s: v for s, v in matched.items() if _family_member(s, family) is None}
            matched.update(named)
    return matched


# A course-description heading: the code at the start of a line (no leading
# row number, unlike a study-plan row), an optional dash, a title - and then
# a line of PROSE (the description itself). Covers "CSC 437 - Cloud
# Computing", the dash-less "ENG 111 Upper-Intermediate English" (general CS
# descriptions) and "MIS 442 Machine Learning" (Business tracks), and titles
# starting with a digit ("GDE 315 - 3D Computer Graphic"). The prose line is
# what rules out tables: the Handbook's "ENG 111 Upper-Intermediate English
# 51 - 120" is followed by "20 DSA", not a sentence.
_DESCRIPTION_HEADING = re.compile(
    # (the heading line can be long: the CS tracks put the prerequisite on it -
    # "CSC362 - Wireless Communication Security - (Prerequisite: ... (CSC261))")
    # and that bracket often wraps onto one more short line - "(CSC110))" -
    # before the prose starts)
    r"(?m)^[ \t]*([A-Z]{2,4})[ \t]?(\d{3,4})\b[ \t]*[-–—]?[ \t]*[A-Z0-9][^\n]{2,220}\n"
    r"(?:[^\n]{1,120}\n)?(?:[ \t]*\n)*"
    r"[ \t]*[A-Z(\"“‘'][^\n]{50,}"  # prose may open with a quote: '“Mathematics II” Course provides ...'
)


def _has_description_heading(text, code):
    return any(f"{m.group(1)} {m.group(2)}" == code for m in _DESCRIPTION_HEADING.finditer(text))


_described_codes_cache = None


# Course codes the sources misprint, -> the real code. "MABA607": the
# Master in Business Analytics' description heading for MBA607 Big Data
# Analytics and Applications (the study plan says MBA607).
CODE_ALIASES = {"MABA 607": "MBA 607",
                # the Master of Accounting and Finance's Thesis: MAF698 in the
                # study plan, MAF699 in the course description - one course
                "MAF 698": "MAF 699", "MAF 699": "MAF 698"}
# Extra titles a source uses for a course (looked up like any other title):
# MBA607's description heading says "Application" (singular).
TITLE_ALIASES = {"MBA 607": ["Big Data Analytics and Application"]}


def described_codes():
    """Every course code that has a description somewhere in the corpus
    (and any alias of one)."""
    global _described_codes_cache
    if _described_codes_cache is None:
        _described_codes_cache = {
            f"{m.group(1)} {m.group(2)}"
            for doc in _document_texts()
            for m in _DESCRIPTION_HEADING.finditer(doc["text"])
        }
        _described_codes_cache |= {alias for alias, real in CODE_ALIASES.items() if real in _described_codes_cache}
    return _described_codes_cache


def _title_key(text):
    """'Constitutional Law (2)' / 'Constitutional Law 2' / 'Principles of
    Accounting II' -> comparable lowercase word strings."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\bii\b", "2", text)
    text = re.sub(r"\bi\b", "1", text)
    text = re.sub(r"\s+e\s*$", "", text)  # the trailing "E" marking an English-taught course
    return " ".join(text.split())


_titles_for_lookup_cache = None


def _titles_for_lookup():
    """{code: {titles}} from the glossary AND from description headings - many
    headings have no dash ("NLAW 252 Constitutional Law (2)"), so the
    glossary alone has no title for those courses."""
    global _titles_for_lookup_cache
    if _titles_for_lookup_cache is None:
        titles = {code: {title} for code, title in build_code_glossary().items()}
        for doc in _document_texts():
            for m in _DESCRIPTION_HEADING.finditer(doc["text"]):
                line = m.group(0).split("\n", 1)[0]
                title = re.sub(r"^[ \t]*[A-Z]{2,4}[ \t]?\d{3,4}\b[ \t]*[-–—]?[ \t]*", "", line)
                title = re.split(r"[ \t]+-[ \t]+\(|\(Prerequisite", title)[0].strip(" -")
                if title:
                    titles.setdefault(f"{m.group(1)} {m.group(2)}", set()).add(title)
        # PhD plan rows ("Elective: PPL704 Advanced Studies in Media
        # Legislation - 3 credit hours"): PhD codes have no glossary entries,
        # so a PhD course WITHOUT a description (PPL704, held back) had no
        # title to match - "What does Advanced Studies in Media Legislation
        # cover?" got "the programme has no such course". Also adds the plan's
        # wording where it differs from the description ("Advanced Studies in
        # Cybercrime Law" = PPL733 "... Information Technology Crimes").
        for doc in _document_texts():
            # (and the MBA's transcribed plan, 2026-12-05: "Year 1, Semester 1:
            # BA603 Data Analytics and Decision Making - ..." - its description
            # says "Data Driven Decision Making"; "(Thesis Track)" rows and
            # "Elective: BA645 Total Quality Management" lines with no " - ")
            if doc["source"].lower().startswith(("phd-in-", "master-in-business-administration",
                                                 "master-in-business-analytics")):
                for m in re.finditer(r"(?m)^(?:Compulsory|Elective|Year \d, Semester \d(?: \([^)]*\))?): "
                                     r"([A-Z]{2,3})(\d{3}) ([^\n(]+?)(?= - | \(|$)", doc["text"]):
                    titles.setdefault(f"{m.group(1)} {m.group(2)}", set()).add(m.group(3).strip())
        # Un-numbered plan rows "MCS625 Data Driven Decision Making 3 -" (the
        # Master in Computer Science plan) - ONLY for codes with no title from
        # anywhere else, so no existing title changes. MCS625 has no
        # description, so its plan row is its only title.
        for doc in _document_texts():
            for m in re.finditer(r"(?m)^([A-Z]{2,4})(\d{3,4}) ([A-Z][A-Za-z&,' ]+?) \d (?:-|[A-Z]{2,4}\s?\d{3,4})\s*$",
                                 doc["text"]):
                code = f"{m.group(1)} {m.group(2)}"
                if code not in titles:
                    titles[code] = {m.group(3).strip()}
        for code, extra in TITLE_ALIASES.items():
            titles.setdefault(code, set()).update(extra)
        _titles_for_lookup_cache = titles
    return _titles_for_lookup_cache


def programmes_printing_code(code):
    """Programme labels of the documents that print `code` ("MCS 625" ->
    {"Master Computer Science"})."""
    compact = code.replace(" ", "")
    return {_program_label(c["source"]) for c in load_all_chunks()
            if re.search(rf"\b{re.escape(code)}\b|\b{re.escape(compact)}\b", c["text"])}


def codes_named_by_title(question, by_programme=True):
    """Course codes whose title appears in the question, for questions that
    name a course instead of giving its code.

    Name-only questions were left to semantic search, which can bury the
    right course: after the LLB descriptors were re-supplied (23 cleanly
    OCR'd law chunks), "What are the prerequisites for Constitutional Law
    2?" no longer retrieved NLAW 252's description at all (0 of 5) - it
    wasn't even in the top 10. Only distinctive titles count - 3+ words, or
    containing a number - so generic phrases like "English Language" or
    "Human Rights" inside ordinary questions don't pull in course chunks."""
    q = f" {_title_key(question)} "
    # a course titled like a whole programme ("MIS 211 Management Information
    # Systems") is not a course name in a question about that programme -
    # matching it buried the fee table under MIS 211's chunks
    programme_names = {_title_key(re.sub(r"^(Bachelor|Master)( of| in)?\s+", "", _program_label(s)))
                       for s in {c["source"] for c in load_all_chunks()}}
    matched_keys = {}
    for code, titles in _titles_for_lookup().items():
        for title in titles:
            key = _title_key(title)
            words = key.split()
            if not (len(words) >= 3 or (len(words) >= 2 and any(w.isdigit() for w in words))):
                continue
            if any(key == name or key in name for name in programme_names):
                continue
            if f" {key} " in q:
                matched_keys.setdefault(code, set()).add(key)
    # the longest title wins: "Big Data Analytics and Application" also
    # contains "Big Data Analytics" (MIS441, MCS621) - a code whose matched
    # titles all sit inside another code's longer matched title is dropped
    all_keys = {k for keys in matched_keys.values() for k in keys}
    codes = {code for code, keys in matched_keys.items()
             if any(not any(k != other and f" {k} " in f" {other} " for other in all_keys) for k in keys)}
    # one title, several programmes: "Data Driven Decision Making" is both
    # MCS625 (Master in CS, undescribed) and BA603 (MBA). When the question
    # names a programme, keep the codes that programme's documents print -
    # otherwise an MBA question got MCS625's "no description" note.
    if len(codes) > 1 and by_programme:
        detected = _detect_program_prefix(question)
        if detected:
            own = {c for c in codes
                   if any(ch["source"].startswith(detected[0]) and c.replace(" ", "") in ch["text"].replace(" ", "")
                          for ch in load_all_chunks())}
            if own:
                return own
    return codes


def exact_code_matches(question, chunks=None):
    """Find any course-code-like tokens in the question (e.g. 'CSC 437') and
    return chunks whose text literally contains that code. Semantic search
    alone is unreliable for exact codes/numbers, so this catches them directly."""
    chunks = chunks if chunks is not None else load_all_chunks()
    codes = set(f"{m.group(1)} {m.group(2)}" for m in CODE_PATTERN.finditer(question.upper()))
    if not codes:
        # no code given - a course named by its title counts as its code
        codes = codes_named_by_title(question)
    if not codes:
        return []
    codes |= {CODE_ALIASES[c] for c in codes if c in CODE_ALIASES}  # "MABA607" -> also MBA607

    # Ranked, not in file order: only the first few retrieved chunks reach the
    # model, and a course can be DESCRIBED in one file but merely MENTIONED
    # (as a prerequisite, a study-plan row) in many others. STA 101's only
    # description is in the Political Science file, while MIS and Accounting
    # files - earlier alphabetically - mention it six times, so in file order
    # the description never made it into the context at all.
    #   0 = the chunk holds the course's own description heading ("STA101 - ...")
    #   1 = it holds a study-plan row for the course ("5 STA101 Principles ...")
    #   2 = any other mention
    ranked = []
    for position, chunk in enumerate(chunks):
        text = chunk["text"]
        text_upper = text.upper()
        best = None
        for code in codes:
            if not (code in text_upper or code.replace(" ", "") in text_upper.replace(" ", "")):
                continue
            prefix, number = code.split(" ")
            code_re = prefix + r"[ \t]?" + number + r"\b"
            if re.search(r"(?m)^[ \t]*" + code_re + r"[ \t]*-", text) or _has_description_heading(text, code):
                rank = 0
            elif re.search(r"(?m)^[ \t]*\d+[ \t]+" + code_re, text):
                rank = 1
            else:
                rank = 2
            best = rank if best is None else min(best, rank)
        if best is not None:
            ranked.append((best, position, chunk))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [chunk for _, _, chunk in ranked]


# A small set of {trigger keyword: must-include chunk phrase} pairs for policy
# facts that are easy for semantic search to miss entirely, because the
# question doesn't phrase things the way the source document does. "what
# about summer semester" doesn't semantically resemble "4.5.1 Definitions...
# 17. Academic Year: ...", even though that's exactly the Handbook's answer
# ("two compulsory semesters and an optional summer semester") - and it has
# produced an answer that flatly denies summer semesters exist at all, which
# contradicts the Handbook's own definition and its summer-specific fees for
# Computer Science students. Same shape as exact_code_matches() above (find
# by literal text, don't leave it to embedding luck), just keyed on a
# whole-document policy phrase instead of a course code. Checked across
# whitespace because the source PDF sometimes wraps the phrase mid-line.
_KEYWORD_GUARANTEED_PHRASES = [
    (re.compile(r"\bsummer\b", re.I), re.compile(r"optional\s+summer\s+semester", re.I)),
    # "what programs/majors are available" doesn't semantically resemble a
    # table titled "5 Fees and Refund Policy / 5.1 Tuition" - but that table,
    # broken down by college, is the only place in the Handbook that actually
    # names every degree program ASU offers. Without this, the model has
    # answered that the Handbook "does not list specific degree programs,"
    # which is false - it does, just inside a fees table semantic search
    # doesn't associate with the question. Matched on "Bachelor's/Master's
    # Degree in" (curly or straight apostrophe - the PDF uses the curly one),
    # which only appears in that fee table across the whole corpus.
    # NOTE (2026-12-07): that table is NO LONGER a complete catalogue - it
    # predates the PhDs and several newer programmes. It is still useful
    # context (it gives each programme's college and fee), but the complete
    # list now comes from programme_catalogue() via chat.ask()'s note, and the
    # system prompt no longer calls this table "the complete catalog".
    (
        re.compile(
            r"\bmajors?\b"
            r"|\b(what|which|list|all)\b[^.?!]{0,25}\b(programs?|programmes?|degrees?)\b"
            r"|\b(programs?|programmes?|degrees?)\b[^.?!]{0,15}\b(available|offered|offer)\b",
            re.I,
        ),
        re.compile(r"(Bachelor|Master)[’']s Degree in", re.I),
    ),
    # "do I have to buy a book for my course" / "are book fees necessary" semantically
    # pattern-matches the library's lost/damaged-book fee paragraph (it's the only
    # "book" + "fee" text that scores well), which produced an answer that pointed
    # the student at the library's lending collection and called buying a book
    # optional - wrong question answered. The actual evidence that textbook
    # purchase is a real, unwaived fee is elsewhere: the financial-aid section
    # explicitly excludes "Books" (alongside "Registration Fees") from any
    # discount, and a separate section describes the University Bookstore that
    # "sells all required textbooks". Force both of those in whenever the
    # question is about book cost/necessity, so the model has the right evidence
    # instead of just whatever semantic search happened to rank first.
    (
        re.compile(
            r"\btextbooks?\b"
            r"|\bbook\s*fees?\b"
            r"|\bbooks?\b[^.?!]{0,30}\b(fee|fees|cost|costs|required|mandatory|optional|buy|buying|purchase|purchasing|need|necessary)\b"
            r"|\b(buy|buying|purchase|purchasing|need)\b[^.?!]{0,30}\bbooks?\b",
            re.I,
        ),
        re.compile(r"Registration Fees\.\s*•\s*Books\.", re.I),
    ),
    (
        re.compile(
            r"\btextbooks?\b"
            r"|\bbook\s*fees?\b"
            r"|\bbooks?\b[^.?!]{0,30}\b(fee|fees|cost|costs|required|mandatory|optional|buy|buying|purchase|purchasing|need|necessary)\b"
            r"|\b(buy|buying|purchase|purchasing|need)\b[^.?!]{0,30}\bbooks?\b",
            re.I,
        ),
        re.compile(r"bookstore sells all required textbooks", re.I),
    ),
    # The LLB (Hons) Law study plan is laid out by Level (S, 4, 5, 6) rather
    # than "Year N - First Semester", so no semester reference is built for
    # it, and semantic search preferred module-descriptor pages: "What modules
    # are in Level 6 of the LLB (Hons) Law?" got "not in the material". An LLB
    # question about its levels / years / modules / study plan always gets
    # the study-plan chunks - matched by the LLB module codes ("ASU_6_LAN"),
    # which only the study plan prints. (Matching its column header instead
    # caught only the first of its two chunks, so Levels 5-6 were missing.)
    # Restricted to the LLB's own files: the BA (Hons) Business Management
    # plan uses the same ASU_n_XXX module codes, and "BA (Hons) Business
    # Management" also says "hons".
    (
        re.compile(r"^(?!.*\b(?:business\s+management|civil\s+engineering|beng)\b)(?=.*\b(?:llb|hons)\b)"
                   r"(?=.*\b(?:levels?|years?|modules|study\s+plan|foundation)\b)", re.I),
        re.compile(r"\bASU[ _]?[S456][ _]+[A-Z0-9]{3}\b"),
        "LLB-Hons-Law",
    ),
    # Same layout for BA (Hons) Business Management (by Level, no
    # "Year N - First Semester" headers, so no semester reference is built).
    (
        re.compile(r"(?=.*\bbusiness\s+management\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|foundation|summer)\b)", re.I),
        re.compile(r"\bASU[ _]?[S456][ _]+[A-Z0-9]{3}\b"),
        "BA-Hons-Business-Managment",
    ),
    # "How much does the BA Business Management programme cost?" retrieved
    # the fee table's neighbouring chunks (MIS, Master CS) but not the one
    # holding Business Management's rows, and the model either said "not in
    # the material" or multiplied MIS's 92.7 BD by 147 (1 of 3 runs).
    (
        re.compile(r"(?=.*\bbusiness\s+management\b)"
                   r"(?=.*\b(?:fees?|costs?|tuition|price|pay|paying|scholarships?|how\s+much|expensive)\b)", re.I),
        re.compile(r"BA \(Hons\) Business Management - "),
        "All-Programmes-Taught-in-English2",
    ),
    # The brochure's Career Paths list (page 2, shared with the entry
    # requirements) didn't make top_k for a careers question, and the model
    # made up a list from the programme's aims (3 of 3 runs).
    (
        re.compile(r"(?=.*\bbusiness\s+management\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "BA-Hons-Business-Managment",
    ),
    # BEng (Hons) Civil Engineering: the same two guarantees (its plan is a
    # transcription, one module per line; its Career Paths list shares
    # brochure page 2 with the entry requirements).
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\bcivil\s+engineering\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|foundation|summer|cats|internship)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z]{3}\b"),
        "BEng-Hons-Civil-Engineering-Study-Plan",
    ),
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\bcivil\s+engineering\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "BEng-Hons-Civil-Engineering",
    ),
    # and BEng (Hons) Mechanical Engineering, same shape
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\bmechanical\s+engineering\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|foundation|summer|cats|internship)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z]{3}\b"),
        "BEng-Hons-Mechanical-Engineering-Study-Plan",
    ),
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\bmechanical\s+engineering\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "BEng-Hons-Mechanical-Engineering",
    ),
    # and BEng (Hons) Architectural Engineering
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\barchitectural\s+engineering\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|foundation|summer|cats|internship)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "BEng-Hons-Architactural-Engineering-Study-Plan",
    ),
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*\barchitectural\s+engineering\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "BEng-Hons-Architactural-Engineering",
    ),
    # and BEng (Hons) Electrical and Electronic Engineering
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*(?<!introduction to )\belectrical\s+(?:(?:and|&)\s+electronic\s+)?engineering\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|foundation|summer|cats|internship)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "BEng-Hons-Electrical-and-Electronic-Engineering-Study-Plan",
    ),
    (
        re.compile(r"^(?!.*\bbridging\b)(?=.*(?<!introduction to )\belectrical\s+(?:(?:and|&)\s+electronic\s+)?engineering\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "BEng-Hons-Electrical-and-Electronic-Engineering",
    ),
    # and BEng (Hons) Civil Engineering (Bridging): plan (its own file name,
    # no "Study-Plan") and the brochure's Career Paths page
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bcivil\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|summer|credits?|internship|hec)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "Civil-Engineering-Bridging-3-4",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bcivil\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "Civil-Engineering-Bridging01",
    ),
    # Its entry requirements run over two chunks (item 6, IELTS 6.0, is a
    # 310-character chunk of its own); neither made top_k, and answers
    # stopped at item 4 (3 of 3).
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bcivil\b)"
                   r"(?=.*\b(?:entry|admission|admit|requirements?|eligib\w*|apply|ielts|qualifications?|diploma)\b)", re.I),
        re.compile(r"Entry Requirements|IELTS"),
        "Civil-Engineering-Bridging01",
    ),
    # BEng (Hons) Mechanical Engineering (Bridging): the same three guarantees
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bmechanical\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|summer|credits?|internship|hec)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "Mechanical-Engineering-Bridging-3",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bmechanical\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "Mechanical-Engineering-Bridging01",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\bmechanical\b)"
                   r"(?=.*\b(?:entry|admission|admit|requirements?|eligib\w*|apply|ielts|qualifications?|diploma)\b)", re.I),
        re.compile(r"Entry Requirements|IELTS"),
        "Mechanical-Engineering-Bridging01",
    ),
    # BEng (Hons) Architectural Engineering (Bridging): the same three guarantees
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\barchitectural\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|summer|credits?|internship|hec)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "Architectural-Engineering-Bridging02",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\barchitectural\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "Architectural-Engineering-Bridging01",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\barchitectural\b)"
                   r"(?=.*\b(?:entry|admission|admit|requirements?|eligib\w*|apply|ielts|qualifications?|diploma)\b)", re.I),
        re.compile(r"Entry Requirements|IELTS"),
        "Architectural-Engineering-Bridging01",
    ),
    # BEng (Hons) Electrical and Electronic Engineering (Bridging): the same three
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\belectric(?:al)?\b)"
                   r"(?=.*\b(?:levels?|years?|modules?|courses?|semesters?|study\s+plan|summer|credits?|internship|hec)\b)", re.I),
        re.compile(r"\bASU_[S456]_[A-Z0-9]{3}\b"),
        "Electrical-Electronic-Engineering-Bridging02",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\belectric(?:al)?\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|employ|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "Electrical-Electronic-Engineering-Bridging01",
    ),
    (
        re.compile(r"(?=.*\bbridging\b)(?=.*\belectric(?:al)?\b)"
                   r"(?=.*\b(?:entry|admission|admit|requirements?|eligib\w*|apply|ielts|qualifications?|diploma)\b)", re.I),
        re.compile(r"Entry Requirements|IELTS"),
        "Electrical-Electronic-Engineering-Bridging01",
    ),
    # Master in Computer Science brochure (added 2026-12-05): its entry
    # requirements run over two chunks - items 6-8 (transfer students, the
    # interview, TOEFL 500) are a 649-character chunk with no heading that
    # an entry question didn't retrieve
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bcomputer\s+science\b)"
                   r"(?=.*\b(?:entry|admission|admit|requirements?|eligib\w*|apply|toefl|english|interview|transfer)\b)", re.I),
        re.compile(r"Entry Requirements|TOEFL"),
        "Master-Computer-Science-1-2",
    ),
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bcomputer\s+science\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?)\b)", re.I),
        re.compile(r"Career Paths"),
        "Master-Computer-Science-1-2",
    ),
    # Master in Law brochure: asked for career paths, the model invented a
    # list (policy analysts, corporate legal departments...) - the Career
    # Paths / Entry Requirements chunk wasn't retrieved
    (
        re.compile(r"(?=.*\bmaster)(?=.*\blaws?\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements"),
        "Master-in-Law-Brochure",
    ),
    # MBA study plan's elective pool ("Which electives can I choose in the
    # MBA?" got "I don't have the list" - the chunk wasn't retrieved)
    (
        re.compile(r"(?=.*\b(?:master|mba)\b)(?=.*\b(?:business\s+administration|mba)\b)"
                   r"(?=.*\b(?:electives?|optional|choose|choice|courses?|study\s+plan|plan|tracks?|thesis|project)\b)",
                   re.I),
        re.compile(r"^Elective: |Programme Elective Courses|Year 1, Semester 1:", re.M),
        "Master-in-Business-Administration-Study-Plan",
    ),
    # Master in Business Analytics brochure: Career Paths / Entry
    # Requirements (TOEFL 500) weren't retrieved for a career question
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bbusiness\s+analytics\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements"),
        "Master-in-Business-Analytics-Brochure",
    ),
    # its study plan (PGCert exit, both options) for structure questions
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bbusiness\s+analytics\b)"
                   r"(?=.*\b(?:exit|certificate|pgcert|courses?|study\s+plan|plan|options?|thesis|project|semesters?|"
                   r"years?|credit)\b)", re.I),
        re.compile(r"PGCert|Year 1, Semester 1:"),
        "Master-in-Business-Analytics-Study-Plan",
    ),
    # Master in International Relations: entry requirements 4-6 (TOEFL 450,
    # interview) are a headingless chunk; the plan / elective pool for
    # structure questions
    (
        re.compile(r"(?=.*\bmaster)(?=.*\binternational\s+relations\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements|TOEFL"),
        "Master-in-International-Relations-Brochure",
    ),
    (
        re.compile(r"(?=.*\bmaster)(?=.*\binternational\s+relations\b)"
                   r"(?=.*\b(?:electives?|optional|choose|choice|courses?|study\s+plan|plan|tracks?|thesis|project|"
                   r"semesters?|years?|credit)\b)", re.I),
        re.compile(r"^Elective: |Year 1, Semester 1:", re.M),
        "Master-in-International-Relations-Study-Plan",
    ),
    # Master in Political Science: Career Paths / entry requirements (TOEFL
    # 450 is requirement 9); the plan / elective pool for structure questions
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bpolitical\s+sciences?\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview|recommendation)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements|TOEFL"),
        "Master-of-Political-Science-1-2",
    ),
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bpolitical\s+sciences?\b)"
                   r"(?=.*\b(?:electives?|optional|choose|choice|courses?|study\s+plan|plan|tracks?|thesis|project|"
                   r"semesters?|years?|credit)\b)", re.I),
        re.compile(r"^Elective: |Year 1, Semester 1:", re.M),
        "Master-of-Political-Science-3",
    ),
    # Master in Human Resources Management: Career Paths / entry requirements
    # (TOEFL 450 is requirement 9); the plan / elective pool
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bhuman\s+resources?\s+management\b|.*\bhrm\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview|recommendation|cipd|professional|"
                   r"affiliat\w*|accredit\w*)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements|TOEFL|CIPD"),
        "Master-in-Human-Resources-Management-1-2",
    ),
    (
        re.compile(r"(?=.*\bmaster)(?=.*\bhuman\s+resources?\s+management\b|.*\bhrm\b)"
                   r"(?=.*\b(?:electives?|optional|choose|choice|courses?|study\s+plan|plan|tracks?|thesis|project|"
                   r"semesters?|years?|credit|compulsory)\b)", re.I),
        re.compile(r"^Elective: |Year 1, Semester 1:", re.M),
        "Master-in-Human-Resources-Management-3",
    ),
    # Master of Accounting and Finance brochure: entry requirement 9 (TOEFL
    # 450) is a headingless chunk; Career Paths
    (
        re.compile(r"(?=.*\bmaster)(?=.*\baccounting\s*(?:and|&)\s*finance\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview|recommendation)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements|TOEFL"),
        "Master-of-Accounting-and-Finance-1-2",
    ),
    # MBA brochure: entry requirement 9 (TOEFL 450) is a headingless chunk
    (
        re.compile(r"(?=.*\b(?:master|mba)\b)(?=.*\b(?:business\s+administration|mba)\b)"
                   r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|admit|"
                   r"requirements?|eligib\w*|apply|toefl|english|interview|recommendation)\b)", re.I),
        re.compile(r"Career Paths|Entry Requirements|TOEFL"),
        "Master-in-Business-Administration-Brochure",
    ),
]

# The two PhD programmes (see _phd_programmes_named): for each, its plan
# (both pages - the schedule and the categorized tables), its elective pool
# (those chunks lack the plan's header line - the categorized table is
# split: asked "Which elective courses can I choose?" about the Business
# Administration PhD, the model said the list wasn't in the material, 2 of
# 2), and its brochure's Career Paths / Entry Requirements page.
_PHD = r"(?=.*\b" + PHD_WORDS_PATTERN + r"(?![a-z]))"
# Which PhD a PhD question means: the one(s) whose subject it names, or ALL of
# them if it names none. "accounting" counts only without "business
# administration" ("Managerial Accounting in the PhD in Business
# Administration" is that PhD). "public law" / "private law" pick one law
# PhD (both if both are named); plain "law" naming neither means both law
# PhDs. ("Private International Law" is a course title, not "private law".)
_PHD_NAMED = {
    "PHD-in-Business-Administration": r"(?=.*\bbusiness\s+administration\b)",
    "PhD-in-Accounting": r"(?!.*\bbusiness\s+administration\b)(?=.*\baccounting\b)",
    "PhD-in-Public-Law": r"(?:(?=.*\bpublic\s+law\b)|(?=.*\blaw\b)(?!.*\bprivate\s+law\b))",
    "PhD-in-Private-Law": r"(?:(?=.*\bprivate\s+law\b)|(?=.*\blaw\b)(?!.*\bpublic\s+law\b))",
}
_PHD_NONE_NAMED = r"(?!.*\bbusiness\s+administration\b)(?!.*\baccounting\b)(?!.*\blaw\b)"
_PHD_SUBJECT = {prefix: f"(?:{named}|{_PHD_NONE_NAMED})" for prefix, named in _PHD_NAMED.items()}
_PHD_PLAN_HEADER = {"PHD-in-Business-Administration": "PhD in Business Administration - Study Plan",
                    "PhD-in-Accounting": "PhD in Accounting - Study Plan",
                    "PhD-in-Public-Law": "PhD in Public Law - Study Plan",
                    "PhD-in-Private-Law": "PhD in Private Law - Study Plan"}
for _prefix, _subject in _PHD_SUBJECT.items():
    _KEYWORD_GUARANTEED_PHRASES += [
        (re.compile(r"^" + _PHD + _subject +
                    r"(?=.*\b(?:years?|courses?|semesters?|study\s+plan|compulsory|credit|dissertation|modules?)\b)", re.I),
         re.compile(re.escape(_PHD_PLAN_HEADER[_prefix])), _prefix + "-Study-Plan"),
        (re.compile(r"^" + _PHD + _subject + r"(?=.*\b(?:electives?|optional|choose|choice)\b)", re.I),
         re.compile(r"^Elective: |Elective Program Courses", re.M), _prefix + "-Study-Plan"),
        (re.compile(r"^" + _PHD + _subject +
                    r"(?=.*\b(?:careers?|jobs?|work|employment|professions?|roles?|graduates?|entry|admission|"
                    r"requirements?|eligib\w*|apply)\b)", re.I),
         # TOEFL: in the Public Law and Business Administration brochures the
         # last entry requirement (English: TOEFL 450) falls into a separate
         # chunk with neither heading - Public Law entry answers left it out
         # 6 of 6 (English and Arabic)
         re.compile(r"Career Paths|Entry Requirements|TOEFL"), _prefix + "-Brochure"),
    ]


def phd_course_status():
    """{code: {programme name: "compulsory" / "elective" / "the dissertation"}}
    from the two PhD plans' categorized tables ("Compulsory: PAC713 ...")."""
    status = {}
    names = {"PHD-in-Business-Administration": "PhD in Business Administration", "PhD-in-Accounting": "PhD in Accounting",
             "PhD-in-Public-Law": "PhD in Public Law", "PhD-in-Private-Law": "PhD in Private Law"}
    for doc in _document_texts():
        for prefix, name in names.items():
            if doc["source"].startswith(prefix + "-Study-Plan"):
                for kind, code in re.findall(r"(?m)^(Compulsory|Elective|Dissertation): ([A-Z]{3}\d{3})", doc["text"]):
                    status.setdefault(code, {})[name] = {"Dissertation": "the dissertation"}.get(kind, kind.lower())
    return status


def phd_status_differences(question):
    """[(code, {programme: status})] for PhD course codes in the question whose
    compulsory / elective status differs between the two PhD programmes."""
    codes = {f"{m.group(1)}{m.group(2)}" for m in CODE_PATTERN.finditer(question.upper())}
    status = phd_course_status()
    return [(c, status[c]) for c in sorted(codes) if c in status and len(set(status[c].values())) > 1]


def keyword_guaranteed_matches(question, chunks=None):
    """Like exact_code_matches(), but for the policy phrases in
    _KEYWORD_GUARANTEED_PHRASES: when the question's trigger keyword is
    present, force-include every chunk containing the paired phrase,
    regardless of how semantic search would have ranked it. An entry's
    optional third element limits it to sources starting with that prefix."""
    chunks = chunks if chunks is not None else load_all_chunks()
    matches = []
    for trigger, phrase, *source_prefix in _KEYWORD_GUARANTEED_PHRASES:
        if not trigger.search(question):
            continue
        for chunk in chunks:
            if source_prefix and not chunk["source"].startswith(source_prefix[0]):
                continue
            if phrase.search(chunk["text"]):
                matches.append(chunk)
    return matches


# LSBU Dual Award module codes: "ASU_6_SML" (level S/4/5/6 + three letters).
# CODE_PATTERN ("CSC 437") doesn't match them, so a question giving one of
# these codes got no exact match - and no "not described" note.
ASU_MODULE_CODE = re.compile(r"\bASU[ _]?([S456])[ _]+([A-Z0-9]{3})\b", re.I)
_ASU_PLAN_ROW = re.compile(
    r"ASU[ _]?([S456])[ _]+([A-Z0-9]{3})\.?[ \t]+([A-Za-z][^\n]*?)[ \t]+(?:\d+|-)[ \t]+(?:S|4|5|6)\b")
BM_PREFIX = "BA-Hons-Business-Managment"
_asu_modules_cache = None


def _asu_code(level, letters):
    return f"ASU_{level.upper()}_{letters.upper()}"


def asu_modules_by_programme():
    """{source prefix: {module code: title}} read from the LLB and BA (Hons)
    Business Management study plans."""
    global _asu_modules_cache
    if _asu_modules_cache is None:
        modules = {}
        for doc in _document_texts():
            for prefix in ("LLB-Hons-Law", BM_PREFIX):
                if doc["source"].startswith(prefix) and "Study-Plan" in doc["source"]:
                    for m in _ASU_PLAN_ROW.finditer(doc["text"]):
                        modules.setdefault(prefix, {}).setdefault(_asu_code(m.group(1), m.group(2)), m.group(3).strip())
        _asu_modules_cache = modules
    return _asu_modules_cache


def business_management_modules():
    """The BA (Hons) Business Management study plan as a list of
    {year, semester, code, title, credits, level, type}, one per row.

    The OCR'd plan prints Semester 1 and Semester 2 side by side on one line
    ("ASU_6_SML Strategic ... 20 6 ASU_6_IOD Individual ... 20 6 Core"), and
    the model mis-paired them: ASU_6_SML was placed in "the first year" and
    called "a level-20 module worth six credit hours", ASU_5_MBI in "the
    fifth year". Rows with two modules: left = Semester 1, right = Semester
    2. Rows with one module marked "HEC Req." are the Year 1 Summer term."""
    for doc in _document_texts():
        if doc["source"].startswith(BM_PREFIX) and "Study-Plan" in doc["source"]:
            text = doc["text"]
            break
    else:
        return []
    rows, year = [], None
    for line in text.splitlines():
        lead = re.match(r"^[ \t]*([1-4])[ \t]+ASU", line)
        if lead:
            year = int(lead.group(1))
        found = list(_ASU_PLAN_ROW.finditer(line))
        if not found or year is None:
            continue
        summer = len(found) == 1 and re.search(r"HEC\s+Req", line, re.I)
        for position, m in enumerate(found):
            credits_level = re.match(r"[ \t]+(\d+|-)[ \t]+(S|4|5|6)\b", line[m.end(3):])
            rows.append({
                "year": year,
                "semester": "Summer" if summer else ("Semester 1", "Semester 2")[min(position, 1)],
                "code": _asu_code(m.group(1), m.group(2)),
                "title": m.group(3).strip(),
                "credits": credits_level.group(1) if credits_level else "?",
                "level": credits_level.group(2) if credits_level else "?",
                "type": "HEC requirement" if summer else "Core",
            })
    return rows


def business_management_plan_reference():
    """One line per module, for the model's context."""
    order = {"Semester 1": 0, "Semester 2": 1, "Summer": 2}
    rows = sorted(business_management_modules(), key=lambda r: (r["year"], order[r["semester"]]))
    if not rows:
        return ""
    lines = [f"  Year {r['year']}, {r['semester']}: {r['code']} {r['title']} - {r['credits']} credits, "
             f"Level {r['level']}, {r['type']}" for r in rows]
    # Asked for entry requirements, the model read "Direct Entry to Level 4"
    # as "the fourth year" - the plan itself puts Level 4 in Year 2.
    levels = {}
    for r in rows:
        levels.setdefault(r["level"], set()).add(r["year"])
    lines.append("  Levels by year in this plan: " + "; ".join(
        f"Level {level} = Year {'/'.join(map(str, sorted(years)))}" for level, years in levels.items()))
    return (
        "BA (Hons) Business Management study plan reference (read from the official study plan, "
        f"{len(rows)} rows, one module per line; 'credits' are the plan's own Credits column, UK CATS "
        "credits (480 in total - the Student Handbook lists the LSBU programmes at 480 CATS); the "
        "brochure's 147 total is in credit hours, a different unit, so don't call these credit hours; "
        "ASU_S_CSS and ASU_S_BCH appear twice because the source lists them twice):\n" + "\n".join(lines)
    )


# Dual Award programmes whose fee-table rows come in two year bands (first
# year; Years 2-4), each with three scholarship tiers: source prefix -> the
# name the fee transcription uses on each of its rows.
_DUAL_AWARD_FEE_NAMES = {
    "LLB-Hons-Law": "LLB (Hons) Law",
    BM_PREFIX: "BA (Hons) Business Management",
    # the four BEng programmes share one set of rows: a header naming all
    # four, then "College of Engineering BEng (Hons) Dual Award - ..." rows
    "BEng-Hons-Civil-Engineering": "BEng (Hons)",
}
FEE_QUESTION = re.compile(
    r"\b(?:fees?|costs?|tuition|price|pay|paying|scholarships?|how\s+much|expensive|cheap(?:er|est)?|afford)\b", re.I)


def dual_award_fee_rows(text):
    """{programme name: [fee-table rows]} for the Dual Award programmes that
    `text` names, read from the transcribed fee table, or {} if `text`
    isn't a fee question. Asked "How much does the LLB (Hons) Law cost?",
    the model had the right chunk but gave only the first-year band in 3 of
    5 runs and said the first-year fee applies to every year in 2 (0 of 5
    complete); Business Management's answers dropped the scholarship tiers
    in 5 of 7."""
    if not FEE_QUESTION.search(text):
        return {}
    # matched directly rather than via _detect_program_prefix, which picks one
    # family - "LLB vs BA (Hons) Business Management fees" needs both
    names = []
    if re.search(r"\bbusiness\s+management\b", text, re.I):
        names.append(_DUAL_AWARD_FEE_NAMES[BM_PREFIX])
    if not re.search(r"\bbridging\b", text, re.I) and re.search(
            r"\b(?:civil|mechanical|architectural)\s+engineering\b"
            r"|(?<!introduction to )\belectrical\s+(?:(?:and|&)\s+electronic\s+)?engineering\b", text, re.I):
        names.append(_DUAL_AWARD_FEE_NAMES["BEng-Hons-Civil-Engineering"])  # one shared set of BEng rows
    # "hons" also appears in "BA (Hons) Business Management" and "BEng (Hons)"
    other_hons = re.sub(r"\b(?:ba|beng)\s*\(?hon(?:ou?r)?s\)?", " ", text, flags=re.I)
    if re.search(r"\bllb\b|\bhons\b|\bhonours\b", other_hons, re.I):
        names.append(_DUAL_AWARD_FEE_NAMES["LLB-Hons-Law"])
    fee_text = next((d["text"] for d in _document_texts() if d["source"].startswith("All-Programmes-Taught-in-English")), "")
    rows = {}
    for name in names:
        lines = [line.strip() for line in fee_text.splitlines() if name in line]
        if lines:
            rows[name] = lines
    return rows


# Every other programme's fee lines, for fee questions. Without them in front
# of it, the model computed totals the documents never print (MIS: "11,124 BD
# over four years" in 3 of 3 runs; Bachelor in Law: 92.700 x 135 =
# "12,514.5 BD"), borrowed a neighbouring programme's line (the Arabic-taught
# Bachelor in Accounting got BAF's scholarship tier; Business Administration
# got the 2,781 BD/year printed only for MIS/BAF/CS; the Bachelor in Law got
# the LLB's 160 BD x 147), or missed the Handbook's rate entirely (Political
# Science, Interior Design: "not in the documents").
# (label, trigger, fee-table name or None, Handbook §5.1 name or None, other
#  programme the student must not be given figures from)
_PROGRAMME_FEES = [
    ("Bachelor in Management Information Systems", r"\bmanagement\s+information\s+systems\b|\bmis\b(?!\s*\d)",
     "Bachelor in Management Information Systems", "Bachelor’s Degree in Management Information Systems", None),
    # Master of Accounting and Finance (added 2026-12-05): Handbook 5.1.1
    # "Master's Degree in Accounting and Finance Sciences" (= ADMIN-17) - a
    # FALLBACK; its own Fees tab (_OWN_FEE_DOCUMENTS) replaces it
    ("Master of Accounting and Finance",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+accounting\s*(?:and|&)\s*finance\b",
     None, "Master’s Degree in Accounting and Finance Sciences",
     "the Bachelor in Accounting and Finance (92.7 BD per credit hour, 2,781 BD per year, its 15% tier)"),
    # not a Master question ("Master of Accounting and Finance" contains it)
    ("Bachelor in Accounting and Finance", r"^(?!.*\bmaster).*\baccounting\s*(?:and|&)\s*finance\b",
     "Bachelor in Accounting and Finance", "Bachelor’s Degree in Accounting and Finance Sciences", None),
    ("Bachelor in Accounting", r"\baccounting\b(?!\s*(?:and|&)\s*finance)",
     None, "Bachelor’s Degree in Accounting",
     "the Bachelor in Accounting and Finance (BAF) - its 2,781 BD per year and its scholarship tier are BAF's"),
    ("Master in Computer Science", r"\bmaster(?:'s|’s)?\s+(?:degree\s+)?(?:in|of)\s+computer\s+science\b",
     "Master in Computer Science", "Master’s Degree in Computer Science", None),
    # the general programme only: the fee table doesn't mention the tracks or Bridging
    ("Bachelor in Computer Science", r"\bbachelor(?:'s|’s)?\s+(?:degree\s+)?(?:in|of)\s+computer\s+science\b"
     r"(?!.*\b(?:cyber|ai\s+track|bridging)\b)",
     "Bachelor in Computer Science", "Bachelor’s Degree in Computer Sciences", None),
    # Master in Law (added 2026-12-05): Handbook 5.1.2 (= ADMIN-17) rate and
    # credit hours. A FALLBACK only - its own Fees tab (_OWN_FEE_DOCUMENTS)
    # replaces these lines whenever it's ingested.
    ("Master in Law", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+laws?\b",
     None, "Master’s Degree in Law",
     "the Master in Computer Science - its 20% / 10% partial scholarships are printed for that programme only"),
    ("Bachelor in Law (Arabic-taught)", r"\bbachelor(?:'s|’s)?\s+(?:degree\s+)?(?:in|of)\s+laws?\b",
     None, "Bachelor’s Degree in Law",
     "the LLB (Hons) Law - its 160 BD per credit hour, 147 credit hours, 6,240 / 5,760 BD per year and its "
     "scholarship tiers belong to the LLB, and the Handbook's 'Bachelor of Law 480 5880' line is the LLB too"),
    # Master in Commercial Law (added 2026-12-05): Handbook 5.1.2 (= ADMIN-17)
    # rate - a FALLBACK; its own Fees tab (_OWN_FEE_DOCUMENTS) replaces it
    ("Master in Commercial Law", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+commercial\s+laws?\b",
     None, "Master’s Degree in Commercial Law",
     "the Master in Computer Science - its 20% / 10% partial scholarships are printed for that programme only"),
    # Master in Business Administration (added 2026-12-05): Handbook 5.1.1 (=
    # ADMIN-17) rate and credit hours + the Master-wide fees; its brochure has
    # no fee section and no fee page is ingested
    ("Master in Business Administration",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+business\s+administration\b|\bmba\b",
     None, "Master’s Degree in Business Administration",
     "the Bachelor of Business Administration (92.700 BD per credit hour, 135 credit hours) or the Master in "
     "Computer Science's 20% / 10% partial scholarships"),
    # not a Master / MBA question ("Master in Business Administration" says
    # "business administration" too - it got this line before the MBA was added)
    ("Bachelor of Business Administration", r"^(?!.*\b(?:master|mba)\b).*\bbusiness\s+administration\b",
     None, "Bachelor’s Degree in Business Administration",
     "MIS / BAF / Computer Science - the 2,781 BD per year and their scholarship tiers are printed for those programmes only"),
    # Master in Human Resources Management (added 2026-12-05): Handbook 5.1
    # "Master's Degree in Human Resources Management" 144.2 x 36 (= ADMIN-17)
    # + the Master-wide fees - a FALLBACK; its own Fees tab
    # (_OWN_FEE_DOCUMENTS) replaces it
    ("Master in Human Resources Management", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+human\s+resources?\s+management\b",
     None, "Master’s Degree in Human Resources Management",
     "the Bachelor of Business Administration's Human Resources track (92.7 BD per credit hour, 2,781 BD per year, "
     "30% / 15%) or the Master in Computer Science's 20% / 10% partial scholarships"),
    # Master in Political Science (added 2026-12-05): Handbook 5.1 "Master's
    # Degree in Political Sciences" (= ADMIN-17) - a FALLBACK; its own Fees
    # tab (_OWN_FEE_DOCUMENTS) replaces it
    ("Master in Political Science", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+political\s+sciences?\b",
     None, "Master’s Degree in Political Sciences",
     "the Bachelor in Political Science (92.700 BD per credit hour, 135 credit hours)"),
    # not a Master question ("Master in Political Science" contains it)
    ("Bachelor in Political Science", r"^(?!.*\bmaster).*\bpolitical\s+sciences?\b",
     None, "Bachelor’s Degree in Political Sciences", "MIS / BAF / Computer Science - their 2,781 BD per year"),
    ("Bachelor in Interior Design", r"\binterior\s+design\b",
     None, "Bachelor’s Degree in Interior Design", "MIS / BAF / Computer Science - their 2,781 BD per year"),
    ("Bachelor in Graphic Design", r"\bgraphic\s+design\b",
     None, "Bachelor’s Degree in Graphic Design", "MIS / BAF / Computer Science - their 2,781 BD per year"),
]


# (label, trigger, fee-page source, line prefix, parent label in
#  _PROGRAMME_FEES, "don't use" note). Before these pages were ingested the
# tracks answered with the Bachelor of Business Administration's Handbook
# rate and CS Bridging with the general CS programme's 2,781 BD/year
# (check_all_fees.py).
_OWN_FEE_DOCUMENTS = [
    # not the Master in Business Analytics (its name contains "business analytics")
    ("Business Analytics Track", r"^(?!.*\bmaster)(?:.*\bbusiness\s+analytics\b|.*\banalytics\s+track\b)",
     "Business-Analytics-Track-Fees", "Business Analytics Track - ", "Bachelor of Business Administration", None),
    ("Human Resources Track", r"\bhuman\s+resources?\s+(?:management\s+)?track\b|\bhr\s+track\b|\btrack\s+in\s+human\s+resources\b",
     "Human-Resources-Track-Fees", "Human Resources Track - ", "Bachelor of Business Administration", None),
    ("Computer Science Bridging Programme",
     r"^(?!.*\b(?:engineering|civil|mechanical|architectural|electric\w*)\b).*\bbridging\b",
     "Bachelor-Computer-Science-Bridging-Fees", "Computer Science Bridging Programme - ", "Bachelor in Computer Science",
     "the general 4-year Bachelor in Computer Science - its 2,781 BD per year and its scholarship totals "
     "(2,363.85 / 2,572.425 BD) belong to that programme"),
    # its own Fees tab: same tuition as the fee table, plus the registration
    # fee and the 20% / 10% scholarships the fee table calls "N/A" - the
    # programme's own page wins (as for the tracks)
    ("Master in Computer Science", r"\bmaster(?:'s|’s)?\s+(?:degree\s+)?(?:in|of)\s+computer\s+science\b",
     "Master-Computer-Science-Fees", "Master in Computer Science - ", "Master in Computer Science",
     "the Bachelor's programmes (92.7 BD per credit hour, 2,781 BD per year and their high-school-average tiers)"),
    # its own Fees tab: same tuition as the Master in CS, NO scholarships -
    # the Master in CS's 20% / 10% must not be borrowed
    ("Master in Law", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+laws?\b",
     "Master-in-Law-Fees", "Master in Law - ", "Master in Law",
     "the Master in Computer Science - its 20% / 10% partial scholarships are on that programme's page only"),
    # the Master in Business Analytics' own Fees tab (its name contains the
    # Bachelor track's "business analytics" - the track's trigger excludes
    # "master"); replaces chat.ask()'s "tuition not listed" stopgap
    ("Master in Business Analytics", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+business\s+analytics\b",
     "Master-in-Business-Analytics-Fees", "Master in Business Analytics - ", "Master in Business Analytics",
     "the Bachelor's Business Analytics track (92.7 BD per credit hour, 2,781 BD per year, 30% / 15% tiers)"),
    # the Master in International Relations' own Fees tab (replaces
    # chat.ask()'s "tuition not listed" stopgap)
    ("Master in International Relations",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+international\s+relations\b",
     "Master-in-International-Relations-Fees", "Master in International Relations - ", "Master in International Relations",
     "the Bachelor in Political Science (92.700 BD per credit hour) or the Student Handbook's 'Master in Political "
     "Science' line"),
    # the Master in Commercial Law's own Fees tab (= the Master in Law's
    # layout, no scholarships)
    ("Master in Commercial Law", r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+commercial\s+laws?\b",
     "Master-in-Commercial-Law-Fees", "Master in Commercial Law - ", "Master in Commercial Law",
     "the Master in Computer Science - its 20% / 10% partial scholarships are on that programme's page only"),
    # the Master in Human Resources Management's own Fees tab (= the Master in
    # Law's layout: no scholarships; summer line visible)
    ("Master in Human Resources Management",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+human\s+resources?\s+management\b",
     "Master-in-Human-Resources-Management-Fees", "Master in Human Resources Management - ",
     "Master in Human Resources Management",
     "the Master in Computer Science's 20% / 10% partial scholarships or the Bachelor of Business Administration's "
     "Human Resources track (92.7 BD per credit hour, 2,781 BD per year, 30% / 15%)"),
    # the Master of Accounting and Finance's own Fees tab (20% / 10%; summer
    # line cut off in the screenshot - the Master-wide note is attached)
    ("Master of Accounting and Finance",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+accounting\s*(?:and|&)\s*finance\b",
     "Master-of-Accounting-and-Finance-Fees", "Master of Accounting and Finance - ", "Master of Accounting and Finance",
     "the Bachelor in Accounting and Finance (92.7 BD per credit hour, 2,781 BD per year, its 15% tier)"),
    # the Master in Political Science's own Fees tab (20% / 10%; summer line
    # cut off in the screenshot - the Master-wide note is attached)
    ("Master in Political Science",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+political\s+sciences?\b",
     "Master-of-Political-Science-Fees", "Master in Political Science - ", "Master in Political Science",
     "the Bachelor in Political Science (92.700 BD per credit hour) or the Master in International Relations "
     "(a different programme)"),
    # the MBA's own Fees tab: same as the Master in Law's
    ("Master in Business Administration",
     r"\bmaster(?:'s|’s|s)?\s+(?:degree\s+)?(?:in|of)\s+business\s+administration\b|\bmba\b",
     "Master-in-Business-Administration-Fees", "Master in Business Administration - ", "Master in Business Administration",
     "the Bachelor of Business Administration (92.700 BD per credit hour) or the Master in Computer Science's 20% / 10% "
     "partial scholarships"),
]

_PHD_QUESTION = PHD_WORDS
_PHD_NAMES = {"PHD-in-Business-Administration": "PhD in Business Administration", "PhD-in-Accounting": "PhD in Accounting",
              "PhD-in-Public-Law": "PhD in Public Law", "PhD-in-Private-Law": "PhD in Private Law"}


def phd_fee_lines(text):
    """{programme name: [its fee lines]} from the PhD fee transcription, for a
    fee question about a PhD - the PhD(s) it names, or all four if it names
    none. {} otherwise.

    The four PhDs come in two pairs with IDENTICAL boilerplate and different
    fee tables (Business Administration / Accounting: 400 BHD per credit hour,
    20%; Public Law / Private Law: 350 BHD, 10%), and the Law pair's
    credit-hour subtotal before scholarship (18,900) equals the other pair's
    final cost (18,900) - the same risk of borrowing a look-alike's figures
    seen with the LLB / BM fees, so the named programme's own rows are
    repeated after the question (see chat.ask)."""
    if not (FEE_QUESTION.search(text) and _PHD_QUESTION.search(text)):
        return {}
    lowered = text.lower()
    fee_text = next((d["text"] for d in _document_texts() if d["source"].startswith("PhD-Programme-Fees")), "")
    found = {}
    for prefix, subject in _PHD_SUBJECT.items():
        if re.search(r"^" + subject, lowered):
            name = _PHD_NAMES[prefix]
            found[name] = [line.strip() for line in fee_text.splitlines() if line.startswith(name + " - ")]
    return found


def programme_fee_lines(text):
    """[(label, [fee lines], has_annual_total, not_from)] for the programmes
    a fee question names - other than the LLB and BA (Hons) Business
    Management, which dual_award_fee_rows() handles - or [] if `text` isn't
    a fee question."""
    if not FEE_QUESTION.search(text):
        return []
    # PhD fees are handled by phd_fee_lines(); without this, "PhD in Business
    # Administration" / "PhD in Accounting" fee questions also got the
    # Bachelor's Handbook lines (the triggers are "business administration"
    # and "accounting")
    if _PHD_QUESTION.search(text):
        return []
    # Dual Award names are handled elsewhere and contain "law" / "management"
    text = re.sub(r"\bllb\b[^.?!—]*|\bba\s*\(?hons\)?\s*business\s+management\b", " ", text, flags=re.I)
    fee_text = next((d["text"] for d in _document_texts() if d["source"].startswith("All-Programmes-Taught-in-English")), "")
    handbook = next((d["text"] for d in _document_texts() if d["source"].startswith("Student-Handbook")), "")
    found = []
    # programmes with their OWN fee page (tracks, CS Bridging): its lines, and
    # not the parent programme's
    skip_parents = set()
    for label, trigger, source, line_prefix, parent, not_from in _OWN_FEE_DOCUMENTS:
        if re.search(trigger, text, re.I):
            own = next((d["text"] for d in _document_texts() if d["source"].startswith(source)), "")
            lines = [f"{label} fee page: {line.strip()}" for line in own.splitlines() if line.startswith(line_prefix)]
            # a Master whose page has no (visible) summer line - the Master in
            # International Relations' screenshot is cut off before it: the
            # fee table's note for all Master programmes applies (asked about
            # summer fees, the answer had said none were given)
            # (a summer line WITH a figure - the cut-off page's note "including
            # any summer-term line, is not visible" mentions summer too)
            if lines and label.startswith("Master") and not any(re.search(r"(?i)summer[^.]*\d", l) for l in lines):
                m = re.search(r"Summer term for ASU Master Programmes[^\n]*", fee_text)
                if m:
                    lines.append(f"ASU fee table note (all Master programmes): {m.group(0).strip()}")
            if lines:
                found.append((label, lines, True, not_from))
                skip_parents.add(parent)
    for label, trigger, table_name, handbook_name, not_from in _PROGRAMME_FEES:
        if label in skip_parents or not re.search(trigger, text, re.I):
            continue
        lines = []
        if table_name:
            lines += [f"ASU fee table: {line.strip()}" for line in fee_text.splitlines()
                      if re.search(re.escape(table_name) + r"\b[ :(]", line)]
        if handbook_name:
            for m in re.finditer(r"(?m)^\s*\d+\.\s+" + re.escape(handbook_name) + r"\s+([\d.]+)\s+(\d+)\s*$", handbook):
                lines.append(f"Student Handbook §5.1 tuition table: {handbook_name} - fee per credit hour "
                             f"{m.group(1)} BD, {m.group(2)} credit hours")
        # the Master in Law: the university-wide Master fees apply (Handbook
        # 5.2.2 registration fees; the fee table's note on Master summer terms)
        if label in ("Master in Law", "Master in Business Administration", "Master in Commercial Law",
                     "Master of Accounting and Finance", "Master in Political Science",
                     "Master in Human Resources Management") and lines:
            for pattern in (r"BHD 250 registration fee for first and second semesters\.?",
                            r"BHD 125 registration fee for the summer semester\.?"):
                m = re.search(pattern, handbook)
                if m:
                    lines.append(f"Student Handbook §5.2.2 Master Degree other fees (all Master programmes): {m.group(0)}")
            m = re.search(r"Summer term for ASU Master Programmes[^\n]*", fee_text)
            if m:
                lines.append(f"ASU fee table note (all Master programmes): {m.group(0).strip()}")
        if lines:
            found.append((label, lines, table_name is not None, not_from))
    return found


def asu_codes_named_by_title(question):
    """ASU_n_XXX codes of modules the question names by TITLE, when it also
    names the programme (BA (Hons) Business Management, a BEng).
    Asked "What is Introduction to Mechanical Engineering about in the BEng
    Mechanical Engineering?", retrieval missed the descriptor page and the
    model said the description wasn't there (3 of 3); same for "Engineering
    Mathematics and Modelling" in Civil Engineering. Titles must be 2+ words,
    and the longest match wins ("Advanced Engineering Mathematics and
    Modelling" is not also "Engineering Mathematics and Modelling")."""
    q = f" {_title_key(question)} "
    titles = {}
    for trigger, modules in ((r"\bbusiness\s+management\b", asu_modules_by_programme().get(BM_PREFIX, {})),
                             (CE_TRIGGER, civil_engineering_modules()),
                             (ME_TRIGGER, {**described_asu_modules(), **mechanical_engineering_modules()}),
                             (AE_TRIGGER, architectural_engineering_modules()),
                             (EE_TRIGGER, {**described_asu_modules(), **electrical_engineering_modules()}),
                             (CB_TRIGGER, {**_descriptor_headings(CB_PREFIX), **civil_bridging_modules(),
                                           **civil_bridging_hec_courses(CB_PREFIX)}),
                             (MB_TRIGGER, {**_descriptor_headings(MB_PREFIX), **mechanical_bridging_modules(),
                                           **civil_bridging_hec_courses(MB_PREFIX)}),
                             (AB_TRIGGER, {**_descriptor_headings(AB_PREFIX), **architectural_bridging_modules(),
                                           **civil_bridging_hec_courses(AB_PREFIX)}),
                             (EB_TRIGGER, {**_descriptor_headings(EB_PREFIX), **electrical_bridging_modules(),
                                           **civil_bridging_hec_courses(EB_PREFIX)})):
        if re.search(trigger, question, re.I):
            # Civil Bridging: one-word titles too ("Foundations", "Hydraulics")
            # - asked in Arabic about "Foundations", the description wasn't
            # retrieved and one of 3 answers invented one. Its titles are all
            # described, so a broader match can't trigger a wrong note.
            min_words = 1 if trigger in (CB_TRIGGER, MB_TRIGGER, AB_TRIGGER, EB_TRIGGER) else 2
            for code, title in modules.items():
                key = _title_key(title.split(" Or ")[0])
                if len(key.split()) >= min_words and f" {key} " in q:
                    titles.setdefault(key, set()).add(code)
    keep = [k for k in titles if not any(k != other and k in other for other in titles)]
    return {code for k in keep for code in titles[k]}


def asu_code_matches(question, chunks=None):
    """Chunks that print an ASU_n_XXX module code given in the question."""
    codes = {_asu_code(m.group(1), m.group(2)) for m in ASU_MODULE_CODE.finditer(question)}
    codes |= asu_codes_named_by_title(question)
    if not codes:
        return []
    # also the descriptor's code for the same module (ASU_5_EDE -> ASU_5_END)
    codes |= {_MODULE_CODE_ALIASES[c] for c in codes if c in _MODULE_CODE_ALIASES}
    chunks = chunks if chunks is not None else load_all_chunks()
    return [c for c in chunks
            if codes & {_asu_code(m.group(1), m.group(2)) for m in ASU_MODULE_CODE.finditer(c["text"])}]


CE_PREFIX = "BEng-Hons-Civil-Engineering"
ME_PREFIX = "BEng-Hons-Mechanical-Engineering"
AE_PREFIX = "BEng-Hons-Architactural-Engineering"  # [sic] - ASU's filename spelling
EE_PREFIX = "BEng-Hons-Electrical-and-Electronic-Engineering"
# main Civil Engineering - NOT the Civil Engineering (Bridging) programme
CE_TRIGGER = r"^(?![\s\S]*\bbridging\b)[\s\S]*\bcivil\s+engineering\b"
CB_PREFIX = "Civil-Engineering-Bridging"
# BEng (Hons) Civil Engineering (Bridging): "bridging" AND "civil" anywhere -
# "bridging" alone is the CS Bridging programme
CB_TRIGGER = r"\bbridging\b[\s\S]*\bcivil\b|\bcivil\b[\s\S]*\bbridging\b"
# main Mechanical Engineering - NOT the Mechanical Engineering (Bridging) programme
ME_TRIGGER = r"^(?![\s\S]*\bbridging\b)[\s\S]*\bmechanical\s+engineering\b"
MB_PREFIX = "Mechanical-Engineering-Bridging"
MB_TRIGGER = r"\bbridging\b[\s\S]*\bmechanical\b|\bmechanical\b[\s\S]*\bbridging\b"
# main Architectural Engineering - NOT the Architectural Engineering (Bridging) programme
AE_TRIGGER = r"^(?![\s\S]*\bbridging\b)[\s\S]*\barchitectural\s+engineering\b"
AB_PREFIX = "Architectural-Engineering-Bridging"
AB_TRIGGER = r"\bbridging\b[\s\S]*\barchitectural\b|\barchitectural\b[\s\S]*\bbridging\b"
# "Electrical and Electronic Engineering", "Electrical & Electronic ...",
# "Electrical Engineering" - but NOT "Introduction to Electrical and
# Electronic Engineering", a Mechanical Engineering module
# main (4-year) Electrical and Electronic Engineering - NOT its Bridging
# programme, whose plan uses codes that are "old" for the 4-year plan
# (ASU_6_DSD, ASU_6_IAE, ...): naming the 4-year programme flags them old,
# naming the Bridging programme must not
EE_TRIGGER = (r"^(?![\s\S]*\bbridging\b)[\s\S]*"
              r"(?<!introduction to )\belectrical\s+(?:(?:and|&)\s+electronic\s+)?engineering\b")
EB_PREFIX = "Electrical-Electronic-Engineering-Bridging"
EB_TRIGGER = r"\bbridging\b[\s\S]*\belectric(?:al)?\b|\belectric(?:al)?\b[\s\S]*\bbridging\b"

# Codes that differ between a study plan and the descriptor document that
# describes the same module (same title): Mechanical's plan says ASU_5_EDE
# Engineering Design / ASU_5_INS Internship where its descriptors say
# ASU_5_END / ASU_5_INT; Electrical's plan says ASU_5_PRC Principles of
# Control where its descriptors say ASU_5_POC; the BEng plans put the
# university (HEC) requirements at Level 4 (ASU_4_BCH) where the
# descriptors use Level S (ASU_S_BCH).
_MODULE_CODE_ALIASES = {
    "ASU_5_EDE": "ASU_5_END",
    "ASU_5_INS": "ASU_5_INT",
    "ASU_5_PRC": "ASU_5_POC",
    "ASU_4_BCH": "ASU_S_BCH",
    "ASU_4_HUR": "ASU_S_HUR",
    "ASU_4_ALA": "ASU_S_ALA",
    "ASU_4_ALN": "ASU_S_ALN",
}


# Study-plan file of each programme whose plan isn't named "...-Study-Plan"
_PLAN_SOURCES = {"Civil-Engineering-Bridging": "Civil-Engineering-Bridging-3-4",
                 "Mechanical-Engineering-Bridging": "Mechanical-Engineering-Bridging-3",
                 "Architectural-Engineering-Bridging": "Architectural-Engineering-Bridging02",
                 "Electrical-Electronic-Engineering-Bridging": "Electrical-Electronic-Engineering-Bridging02"}


def _is_plan_source(source, prefix):
    return source.startswith(_PLAN_SOURCES.get(prefix, prefix)) and (
        prefix in _PLAN_SOURCES or "Study-Plan" in source)


def _transcribed_plan_modules(prefix):
    """{code: title} from a transcribed study plan, which writes one row per
    line: "Year 2, Semester 1: ASU_4_EMM Engineering Mathematics and
    Modelling - 20 CATS, ..." (BEng programmes; the Civil Bridging plan says
    "credits")."""
    found = {}
    for doc in _document_texts():
        if _is_plan_source(doc["source"], prefix):
            found.update({m.group(1): m.group(2).strip()
                          # [A-Z0-9]: Architectural has ASU_5_AD1 / AD2 / ASU_6_AD3
                          for m in re.finditer(r"(?m)^Year \d, (?:Semester \d|Summer): (ASU_[S456]_[A-Z0-9]{3}) (.+?)"
                                               r" - \d+ (?:CATS|credits)", doc["text"])})
    return found


def _plan_codes(prefix):
    """Every module code printed in a programme's study plan, including the
    second code of an "ASU_4_ALA ... Or ASU_4_ALN ..." row."""
    return {_asu_code(m.group(1), m.group(2))
            for doc in _document_texts() if _is_plan_source(doc["source"], prefix)
            for m in ASU_MODULE_CODE.finditer(doc["text"])}


def civil_engineering_modules():
    return _transcribed_plan_modules(CE_PREFIX)


def mechanical_engineering_modules():
    return _transcribed_plan_modules(ME_PREFIX)


def architectural_engineering_modules():
    return _transcribed_plan_modules(AE_PREFIX)


def electrical_engineering_modules():
    return _transcribed_plan_modules(EE_PREFIX)


def civil_bridging_modules():
    return _transcribed_plan_modules(CB_PREFIX)


def mechanical_bridging_modules():
    return _transcribed_plan_modules(MB_PREFIX)


def architectural_bridging_modules():
    return _transcribed_plan_modules(AB_PREFIX)


def electrical_bridging_modules():
    return _transcribed_plan_modules(EB_PREFIX)


def civil_bridging_hec_courses(prefix=None):
    """{code: title} of the Civil Bridging plan's HEC compulsory rows
    ("HEC compulsory: ASU_S_BCH Bahrain Civilization and History - 0
    credits") - not "Year N" rows, so not in civil_bridging_modules().
    Asked "What is Bahrain Civilization and History in the Civil Engineering
    Bridging programme?", the model answered with the CS programmes' "HBH
    105" (3 of 3) until the title mapped to ASU_S_BCH."""
    for doc in _document_texts():
        if _is_plan_source(doc["source"], prefix or CB_PREFIX):
            found = {m.group(1): m.group(2).strip()
                     for m in re.finditer(r"(?m)^HEC compulsory: (ASU_S_[A-Z]{3}) (.+?)(?: or ASU_S_[A-Z]{3} .+?)? - 0 credits",
                                          doc["text"])}
            if found:
                return found
    return {}


def programmes_of_asu_codes(question):
    """Source prefixes of the programmes whose study plan contains the
    ASU_n_XXX codes named in the question (empty if none)."""
    codes = {_asu_code(m.group(1), m.group(2)) for m in ASU_MODULE_CODE.finditer(question)}
    if not codes:
        return set()
    return {prefix for prefix, plan in _asu_plans().items() if codes & plan}


def _asu_plans():
    """{source prefix: set of ASU_n_XXX codes in that programme's study plan}."""
    plans = {prefix: _plan_codes(prefix)
             for prefix in (CE_PREFIX, ME_PREFIX, AE_PREFIX, EE_PREFIX, CB_PREFIX, MB_PREFIX, AB_PREFIX, EB_PREFIX)}
    plans[BM_PREFIX] = set(asu_modules_by_programme().get(BM_PREFIX, {}))
    plans["LLB-Hons-Law"] = set(asu_modules_by_programme().get("LLB-Hons-Law", {}))
    return plans


def asu_code_ownership_mismatches(question):
    """[(code, [programmes the question names that DON'T have it], [programmes
    whose study plan has it])] for every ASU_n_XXX code in the question that
    belongs to none of the programmes the question names by name.

    programmes_of_asu_codes() only reranked chunks. Asked "What does a Year 4
    module with no published description cover in the BA (Hons) Business
    Management programme, for example ASU_6_IGP?" - ASU_6_IGP is BEng
    Mechanical Engineering's Individual Graduation Project, in no BM plan - the
    answer placed it in BM's Year 4 as a Level 6, 20-credit module (2026-12-05
    re-run, Q22). Nothing told the model the code isn't BM's."""
    named = named_programme_labels(question)
    if not named:
        return []
    out = []
    for m in ASU_MODULE_CODE.finditer(question):
        code = _asu_code(m.group(1), m.group(2))
        owners = {_program_label(prefix) for prefix in programmes_of_asu_codes(code)}
        if owners and not (owners & named) and code not in {c for c, *_ in out}:
            # the named programmes' own modules at the same level
            level = code[:6]
            same_level = sorted({c for prefix, plan in _asu_plans().items() if _program_label(prefix) in named
                                 for c in plan if c.startswith(level)})
            out.append((code, sorted(named), sorted(owners), same_level))
    return out


# A module heading in a BEng descriptor document: "Design and Practice
# (ASU_4 DAP)" in Mechanical's, "Design and Practice ASU_4 DAP" (no
# brackets, odd OCR spacing like "ASU_S _HUR") in Electrical's.
_DESCRIPTOR_HEADING = re.compile(
    r"(?m)^[ \t]*([A-Z][^\n()]{2,80}?)[ \t]*\(?ASU[ _]?([S456])[ _]+([A-Z0-9]{3})\)?[ \t]*$")
# ... and code first, in the Civil Engineering (Bridging) descriptors:
# "ASU_6_SA1 Structural Design and Analysis 1"
_DESCRIPTOR_HEADING_CODE_FIRST = re.compile(
    r"(?m)^[ \t]*ASU[ _]?([S456])[ _]+([A-Z0-9]{3})[ \t]+([A-Z][^\n]{2,80}?)[ \t]*$")
_described_asu_cache = None


def _descriptor_headings(prefix=None):
    """{code: title} of the module headings in descriptor documents (all of
    them, or one programme's)."""
    found = {}
    for doc in _document_texts():
        # the Civil Bridging descriptor file is "Civil-Engineering-Bridging-1-5-8"
        is_descriptor = re.search(r"Descriptor|Description", doc["source"]) or "Module Descriptors" in doc["text"]
        if is_descriptor and (prefix is None or doc["source"].startswith(prefix)):
            for m in _DESCRIPTOR_HEADING.finditer(doc["text"]):
                found.setdefault(_asu_code(m.group(2), m.group(3)), m.group(1).strip())
            for m in _DESCRIPTOR_HEADING_CODE_FIRST.finditer(doc["text"]):
                found.setdefault(_asu_code(m.group(1), m.group(2)), m.group(3).strip())
    return found


def described_asu_modules():
    """{code: title} for every ASU_n_XXX module that has a description in a
    descriptor document. The LLB descriptors have titles only, no codes -
    they're handled by title where needed."""
    global _described_asu_cache
    if _described_asu_cache is None:
        _described_asu_cache = _descriptor_headings()
    return _described_asu_cache


def _is_described(code):
    described = described_asu_modules()
    return code in described or _MODULE_CODE_ALIASES.get(code) in described


# BEng programmes whose own descriptor document is the OLD curriculum's but
# partly still current: (programme, trigger, prefix).
_PARTIAL_DESCRIPTOR_PROGRAMMES = [
    ("BEng (Hons) Mechanical Engineering", ME_TRIGGER, ME_PREFIX),
    ("BEng (Hons) Electrical and Electronic Engineering", EE_TRIGGER, EE_PREFIX),
]


def outdated_descriptions(prefix):
    """{code: title} of modules a programme's descriptor document describes
    that are NOT in that programme's current study plan (old curriculum)."""
    plan = _plan_codes(prefix)
    plan_aliases = plan | {_MODULE_CODE_ALIASES.get(c) for c in plan}
    return {code: title for code, title in _descriptor_headings(prefix).items() if code not in plan_aliases}


def outdated_mechanical_descriptions():
    return outdated_descriptions(ME_PREFIX)


def _programmes_without_descriptors():
    """[(programme name, trigger regex, {code: title} of its modules that are
    described NOWHERE in the corpus, extra warning or None)]:
    - BA (Hons) Business Management: ASU never published descriptors
      (confirmed with Omar). Its foundation modules shared with the LLB by
      code (ASU_S_IEN Intermediate English, ...) are described there.
    - BEng (Hons) Civil / Architectural Engineering: the site's "Module
      Descriptors" link serves the OLD curriculum - not ingested. What they
      share by code AND title with Mechanical/Electrical's descriptors
      (ASU_4_EMM, ASU_5_AMM, ASU_5_INS, the HEC requirements) counts as
      described (confirmed with Omar).
    - BEng (Hons) Mechanical / Electrical and Electronic Engineering: their
      descriptor documents are the old curriculum's but partly still current;
      the rest of the plan has no description, and the documents also
      describe OLD modules (Project ASU_6_PRO, ...) - the model must not pass
      those off as the new ones."""
    modules = asu_modules_by_programme()
    llb = modules.get("LLB-Hons-Law", {})
    bm = {code: title for code, title in modules.get(BM_PREFIX, {}).items() if code not in llb}
    ce = {code: title for code, title in civil_engineering_modules().items()
          if code not in ("ASU_4_BCH", "ASU_4_HUR", "ASU_4_ALA", "ASU_4_ALN") and not _is_described(code)}
    ae = {code: title for code, title in architectural_engineering_modules().items() if not _is_described(code)}
    found = [("BA (Hons) Business Management", r"\bbusiness\s+management\b", bm, None),
             ("BEng (Hons) Civil Engineering", CE_TRIGGER, ce, None),
             ("BEng (Hons) Architectural Engineering", AE_TRIGGER, ae, None)]
    for programme, trigger, prefix in _PARTIAL_DESCRIPTOR_PROGRAMMES:
        own = {code: title for code, title in _transcribed_plan_modules(prefix).items() if not _is_described(code)}
        old = ", ".join(f"{title} ({code})" for code, title in outdated_descriptions(prefix).items())
        short = programme.replace("BEng (Hons) ", "")
        found.append((programme, trigger, own,
                      f"The {short} module descriptor document also describes modules that are NOT in the "
                      f"current study plan - {old} - which are different modules: do not use their "
                      "descriptions for this one, even if the names sound similar."))
    return found


def outdated_modules_asked(question, programme_text=""):
    """[(programme, code, title)] of old-curriculum modules the question asks
    about. By code: flagged for a programme if the question/topic names that
    programme, or if the code is in NO current BEng plan (ASU_6_IAE is old
    for Electrical but current for Mechanical, so a bare "ASU_6_IAE" isn't
    "old"). By title: only when the programme is named, the title is 2+
    words, and it isn't part of a current module's title ("Project"
    ASU_6_PRO is inside "Group Design Graduation Project")."""
    text = f"{question} {programme_text}"
    asked_codes = {_asu_code(m.group(1), m.group(2)) for m in ASU_MODULE_CODE.finditer(question)}
    # incl. the Bridging plans: Mechanical Bridging still uses ASU_5_END,
    # ASU_5_INT and ASU_6_PRO - "old" for the 4-year Mechanical plan only
    current_anywhere = set().union(*(_plan_codes(p) for p in (CE_PREFIX, ME_PREFIX, AE_PREFIX, EE_PREFIX,
                                                              CB_PREFIX, MB_PREFIX, AB_PREFIX, EB_PREFIX)))
    current_anywhere |= {_MODULE_CODE_ALIASES.get(c) for c in current_anywhere}
    found = []
    for programme, trigger, prefix in _PARTIAL_DESCRIPTOR_PROGRAMMES:
        old = outdated_descriptions(prefix)
        named = re.search(trigger, text, re.I)
        asked = {c for c in asked_codes & set(old) if named or c not in current_anywhere}
        if named:
            q = f" {_title_key(question)} "
            current = [_title_key(t) for t in _transcribed_plan_modules(prefix).values()]
            asked |= {code for code, title in old.items()
                      if len(_title_key(title).split()) >= 2 and f" {_title_key(title)} " in q
                      and not any(_title_key(title) in c for c in current)}
        found += [(programme, code, old[code]) for code in sorted(asked)]
    return found


def undescribed_modules(question, programme_text=""):
    """Modules of a programme with no descriptors that the question asks
    about, as [(programme, code, title)] - so chat.ask() can tell the model
    their content isn't described rather than let it invent a description
    from the title. A module counts as asked about if its code is in the
    question, or its title is and the question/topic names its programme."""
    asked_codes = {_asu_code(m.group(1), m.group(2)) for m in ASU_MODULE_CODE.finditer(question)}
    found = []
    for programme, trigger, own, _ in _programmes_without_descriptors():
        asked = asked_codes & set(own)
        if re.search(trigger, f"{question} {programme_text}", re.I):
            q = f" {_title_key(question)} "
            asked |= {code for code, title in own.items() if f" {_title_key(title)} " in q}
        found += [(programme, code, own[code]) for code in sorted(asked)]
    return found


def programme_module_warning(programme):
    """The extra warning for a programme without descriptors, or None."""
    return next((w for p, _, _, w in _programmes_without_descriptors() if p == programme), None)


def undescribed_business_management_modules(question, programme_text=""):
    """[(code, title)] - undescribed_modules() for Business Management only."""
    return [(code, title) for programme, code, title in undescribed_modules(question, programme_text)
            if programme.startswith("BA (Hons) Business Management")]


# ASU has more than one program sharing a short name - notably a Bachelor's AND a
# Master's program both called "Computer Science", with separate study plans
# (Bachelor-Computer-Science-*.pdf vs Master-Computer-Science-*.pdf). A short,
# generic follow-up like "what about second semester" carries no course code, so
# semantic search alone has to pick the right degree level purely from embedding
# similarity - and a cleanly-OCR'd table from the WRONG program can easily score
# higher than a messier one from the RIGHT program. condense_question() is asked
# to spell out "Bachelor of Computer Science" / "Master of Computer Science"
# explicitly so the rewritten question carries that signal, but an LLM rewrite
# can still drop it - so this is re-checked and enforced deterministically here
# rather than trusted to prompt-following alone.
# The Cyber Security track reuses the general programme's CSC codes, sometimes
# with a different prerequisite (CSC 221 needs CSC 112 there, CSC 212 here).
_CS_FAMILY_PREFIXES = ("Bachelor-Computer-Science", "Master-Computer-Science", "BS-CS-cyber-security-track",
                       "BS-in-Computer-science-AI-track", "Bachelor-Computer-Science-Bridging")
# The Law family: an English-taught LLB (Hons) Law and an Arabic-taught
# Bachelor in Law, with different entry requirements, courses and fees. Tested
# example: "what are the admission requirements for the Bachelor in Law" put
# the LLB brochure at ranks 3-4 and the Bachelor in Law's own entry-requirements
# page at rank 12 - so the bot confidently gave the LLB's 60% + IELTS 4.5
# instead of the Bachelor in Law's 70% (interview for 60-70%).
_LAW_FAMILY_PREFIXES = ("LLB-Hons-Law", "Bachelor-in-Law-AR")
_MASTER_LAW_FAMILY_PREFIXES = ("Master-in-Law", "PhD-in-Public-Law", "PhD-in-Private-Law", "LLB-Hons-Law",
                               "Bachelor-in-Law-AR", "Master-in-Commercial-Law")
# Course codes the Master in Law and the Master in Commercial Law share (same
# code and title - College of Law course sharing, stored per programme) whose
# STATUS differs between them; the others (ML601 compulsory in both, ML615 and
# MCL629 electives in both) match. From both programmes' documents.
MASTER_LAW_SHARED_STATUS = {
    "ML 611": {"Master in Law": "compulsory (a programme compulsory course for both paths)",
               "Master in Commercial Law": "an elective (one of its 8 elective courses)"},
    "MCL 620": {"Master in Law": "compulsory on the Private Law path only",
                "Master in Commercial Law": "compulsory"},
}
# Codes the Master in Political Science and the Master in International
# Relations share (same code, title and description - the College of
# Administrative Sciences' common POL backbone, stored per programme) whose
# STATUS or PLACEMENT differs; POL611 / POL641 (compulsory, Year 1 S1 in
# both) and POL644-646 (electives in both) match. From both study plans.
# The Master in Human Resources Management's study plan lists these MBA
# courses (same code and title); its own course descriptions don't describe
# them - see chat.ask()
HRM_PLAN_MBA_CODES = {"BA 602", "BA 603", "BA 653", "BA 663"}
POLITICAL_MASTERS_SHARED_STATUS = {
    "POL 643": {"Master in Political Science": "compulsory (Year 2, First Semester)",
                "Master in International Relations": "an elective (one of its 7 elective courses)"},
    "POL 642": {"Master in Political Science": "compulsory in Year 1, Second Semester",
                "Master in International Relations": "compulsory in Year 2, First Semester"},
}
# The design family: Interior Design and Graphic Design come from the same
# college, with near-identical brochure wording (identical entry
# requirements) and even shared courses (IND 4053, IND 2097, ADE 1091/1110).
# Tested: a Graphic Design Year 4 question pulled an Interior Design course-
# description chunk into its context.
_DESIGN_FAMILY_PREFIXES = ("Bachelor-of-Interior-Design", "Bachelor-of-Graphic-Design")
# Business Administration and its Business Analytics track share most of
# their codes - including BA 344, which is Supply Chain Management in both
# but ALSO the track plan's (mis)code for Database Systems.
# The English-taught BA (Hons) Business Management (LSBU Dual Award) is in the
# same family: different programme, same subject area, overlapping course
# titles ("Principles of Management" is BA101 in the Arabic-taught ones).
_BUSINESS_FAMILY_PREFIXES = ("Bachelor-of-Business-Administration", "Business-Analytics-Track", "Human-Resources-Track",
                             "BA-Hons-Business-Managment", "PHD-in-Business-Administration",
                             "Master-in-Business-Administration", "Master-in-Business-Analytics",
                             "Master-in-Human-Resources-Management")
# The English-taught Bachelor in Accounting and Finance (ACF codes) and the
# Arabic-taught Bachelor in Accounting (ACC codes): no shared codes, but the
# names overlap ("bachelor in accounting" is inside "bachelor in accounting
# and finance") and the brochures cover the same subject.
_ENGINEERING_FAMILY_PREFIXES = ("BEng-Hons-Civil-Engineering", "BEng-Hons-Mechanical-Engineering",
                                "BEng-Hons-Architactural-Engineering",
                                "BEng-Hons-Electrical-and-Electronic-Engineering",
                                "Civil-Engineering-Bridging", "Mechanical-Engineering-Bridging",
                                "Architectural-Engineering-Bridging", "Electrical-Electronic-Engineering-Bridging")
_ACCOUNTING_FAMILY_PREFIXES = ("Bachelor-of-Accounting", "Bachelor-in-Accounting-and-Finance", "PhD-in-Accounting",
                               "Master-of-Accounting-and-Finance")
# the two PhD programmes - they share course codes (PBA701, PBA733, PBA751,
# PAC713) with DIFFERENT compulsory/elective status, so naming one must push
# the other's chunks back
# The PhD in Public Law shares no codes with them (PPL / PRL), but uses the
# same brochure / plan template ("12 Courses + Dissertation", "Preparatory
# Course for Doctoral Dissertation"), so it is in the family too.
# The two College of Administrative Sciences Masters share their POL6xx
# backbone (POL611, POL641-646: same codes, titles and description text) -
# naming one must push the other's copies back; the Bachelor in Political
# Science is the same department.
_POLITICAL_FAMILY_PREFIXES = ("Master-in-International-Relations", "Master-of-Political-Science",
                              "Bachelor-of-Political-Science")
_PHD_FAMILY_PREFIXES = ("PHD-in-Business-Administration", "PhD-in-Accounting", "PhD-in-Public-Law",
                        "PhD-in-Private-Law")

# (keywords, source prefix of the named program, prefixes of its whole family,
#  promote). Checked in order, first match wins - so the LLB entry, whose
# keywords are the more specific ones, has to come before the Bachelor in Law,
# since the LLB's formal name "Bachelor of Laws" contains "bachelor of law".
# `promote` additionally moves the named program's own chunks to the front.
# The CS family doesn't use it (its behaviour is unchanged from before the Law
# programmes were added); the Law family needs it, because demoting the LLB
# alone only lifted the right page from rank 12 to ~10, still outside top_k.
_PROGRAM_FAMILIES = [
    # must come before the general Bachelor entry: a cyber-track question
    # usually also says "bachelor in computer science"
    (("cyber security", "cybersecurity", "cyber-security"),
     "BS-CS-cyber-security-track", _CS_FAMILY_PREFIXES, True),
    # the Bridging Programme (diploma holders entering Year 3): also says
    # "computer science", so it must come before the general entry
    (("bridging",),
     "Bachelor-Computer-Science-Bridging", _CS_FAMILY_PREFIXES, True),
    # "artificial intelligence" alone is NOT a trigger: it's also the name of
    # CSC 351, a course in both tracks
    (("ai track", "ai-track", "artificial intelligence track", "track in artificial intelligence",
      "track in ai"),
     "BS-in-Computer-science-AI-track", _CS_FAMILY_PREFIXES, True),
    (("bachelor of computer science", "bachelor computer science", "bachelor in computer science"),
     "Bachelor-Computer-Science", _CS_FAMILY_PREFIXES, False),
    (("master of computer science", "master computer science", "master in computer science"),
     "Master-Computer-Science", _CS_FAMILY_PREFIXES, False),
    # must come before the LLB entry: "BA (Hons) Business Management" also
    # says "hons", and the first match picks the family
    (("business management",),
     "BA-Hons-Business-Managment", _BUSINESS_FAMILY_PREFIXES, True),
    # also before the LLB: "BEng (Hons) ... Engineering" says "hons". The two
    # BEng programmes share a template, codes (ASU_S_APM, ASU_4_EMM, ...)
    # and the brochure wording, so naming one demotes the other.
    (("civil engineering",),
     "BEng-Hons-Civil-Engineering", _ENGINEERING_FAMILY_PREFIXES, True),
    (("mechanical engineering",),
     "BEng-Hons-Mechanical-Engineering", _ENGINEERING_FAMILY_PREFIXES, True),
    (("architectural engineering",),
     "BEng-Hons-Architactural-Engineering", _ENGINEERING_FAMILY_PREFIXES, True),
    (("electrical and electronic engineering", "electrical & electronic engineering", "electrical engineering"),
     "BEng-Hons-Electrical-and-Electronic-Engineering", _ENGINEERING_FAMILY_PREFIXES, True),
    # Master in Law (Arabic-taught): its Public Law / Private Law PATHS share
    # names and subject matter with the two law PhDs, and "law" with the LLB
    # and the Bachelor in Law - naming it promotes its files, demotes those
    (("master in law", "master of law", "master's in law", "masters in law", "master degree in law",
      "master's degree in law"),
     "Master-in-Law", _MASTER_LAW_FAMILY_PREFIXES, True),
    # Master in Commercial Law (added 2026-12-05) - shares ML601, ML611,
    # ML615, MCL620, MCL629 with the Master in Law
    (("master in commercial law", "master of commercial law", "master's in commercial law",
      "masters in commercial law", "master's degree in commercial law", "master degree in commercial law"),
     "Master-in-Commercial-Law", _MASTER_LAW_FAMILY_PREFIXES, True),
    (("llb", "hons"),
     "LLB-Hons-Law", _LAW_FAMILY_PREFIXES, True),
    (("bachelor in law", "bachelor of law", "bachelor's in law", "bachelor degree in law"),
     "Bachelor-in-Law-AR", _LAW_FAMILY_PREFIXES, True),
    # same shape as the CS family: the track is the specific match (promote),
    # the general programme the generic one ("... Business Analytics Track of
    # the Bachelor in Business Administration" also says "business
    # administration")
    # the Master in Business Analytics (added 2026-12-05) - its name contains
    # the track's keyword; see the containment rule in _detect_program_prefix
    (("master in business analytics", "master of business analytics", "master's in business analytics",
      "masters in business analytics", "master's degree in business analytics", "master degree in business analytics"),
     "Master-in-Business-Analytics", _BUSINESS_FAMILY_PREFIXES, True),
    (("business analytics", "analytics track"),
     "Business-Analytics-Track", _BUSINESS_FAMILY_PREFIXES, True),
    # Master in International Relations (added 2026-12-05): same department
    # and subject area as the Bachelor in Political Science (POL codes)
    (("master in international relations", "master of international relations", "master's in international relations",
      "masters in international relations", "master's degree in international relations",
      "master degree in international relations"),
     "Master-in-International-Relations", _POLITICAL_FAMILY_PREFIXES, True),
    # Master in Political Science (added 2026-12-05): shares POL611 and
    # POL641-646 with the Master in International Relations
    (("master in political science", "master of political science", "master's in political science",
      "masters in political science", "master's degree in political science", "master degree in political science",
      "master in political sciences", "master of political sciences"),
     "Master-of-Political-Science", _POLITICAL_FAMILY_PREFIXES, True),
    # not "human resource(s)" alone: BA231 Human Resources Management is a
    # course in all three business programmes, and most HR-track course
    # names contain the phrase
    (("human resources track", "human resource track", "hr track", "track in human resources",
      "human resources management track"),
     "Human-Resources-Track", _BUSINESS_FAMILY_PREFIXES, True),
    # the MBA: specific (promote) - "Master in Business Administration" also
    # says "business administration", the generic Bachelor entry below
    # Master in Human Resources Management (added 2026-12-05): its plan lists
    # the MBA's BA602 / BA603 / BA653 / BA654 / BA663; not the Bachelor's
    # Human Resources track ("human resources management track" is that
    # track's keyword, and needs "track")
    (("master in human resources management", "master of human resources management",
      "master's in human resources management", "masters in human resources management",
      "master's degree in human resources management", "master degree in human resources management",
      "master in human resource management", "master of human resource management",
      "master in hrm", "master's in hrm", "master in hr", "master's in hr"),
     "Master-in-Human-Resources-Management", _BUSINESS_FAMILY_PREFIXES, True),
    (("master in business administration", "master of business administration", "master's in business administration",
      "masters in business administration", "master's degree in business administration",
      "master degree in business administration"),
     "Master-in-Business-Administration", _BUSINESS_FAMILY_PREFIXES, True),
    (("business administration",),
     "Bachelor-of-Business-Administration", _BUSINESS_FAMILY_PREFIXES, False),
    # same shape again: Accounting and Finance is the specific match, plain
    # "bachelor of/in accounting" the generic one
    # the Master of Accounting and Finance (added 2026-12-05) - its name
    # contains BAF's keyword; the containment rule drops BAF's match
    (("master of accounting and finance", "master in accounting and finance", "master's in accounting and finance",
      "masters in accounting and finance", "master's degree in accounting and finance",
      "master degree in accounting and finance", "master of accounting & finance", "master in accounting & finance"),
     "Master-of-Accounting-and-Finance", _ACCOUNTING_FAMILY_PREFIXES, True),
    (("accounting and finance", "accounting & finance"),
     "Bachelor-in-Accounting-and-Finance", _ACCOUNTING_FAMILY_PREFIXES, True),
    (("bachelor of accounting", "bachelor in accounting", "bachelor's in accounting",
      "bachelor degree in accounting"),
     "Bachelor-of-Accounting", _ACCOUNTING_FAMILY_PREFIXES, False),
    (("interior design",),
     "Bachelor-of-Interior-Design", _DESIGN_FAMILY_PREFIXES, True),
    (("graphic design",),
     "Bachelor-of-Graphic-Design", _DESIGN_FAMILY_PREFIXES, True),
]


def _family_member(source, family):
    """The family prefix `source` belongs to - the LONGEST one it starts with,
    or None. Longest matters: "Bachelor-Computer-Science-Bridging-3-5.pdf"
    also starts with the general programme's "Bachelor-Computer-Science",
    and a plain startswith() test counted Bridging files as general CS."""
    matches = [prefix for prefix in family if source.startswith(prefix)]
    return max(matches, key=len) if matches else None


def _detect_program_prefix(text):
    """Return (prefixes, family_prefixes, promote) for the program(s) named in
    `text`, or None if no program in an ambiguous family is named specifically
    enough to disambiguate.

    `prefixes` is a tuple: a comparison question can name several members of
    one family ("the AI track vs the Cyber Security track") and all of them
    are promoted - returning only the first one demoted the second, so a
    comparison retrieved only Cyber Security chunks. Within a family, a
    specific match (promote=True, e.g. a CS track) overrides a generic one
    (promote=False) whose keywords it also contains ("Bachelor of Computer
    Science Cyber Security Track" also says "bachelor of computer science")."""
    lowered = text.lower()
    # BEng (Hons) Civil Engineering (Bridging) needs "bridging" AND "civil",
    # which keyword lists can't express - and "bridging" alone is CS
    # Bridging, "civil engineering" alone the main Civil programme
    # PhD: which of the two (or both, if the question names neither subject)
    if PHD_WORDS.search(lowered):
        phds = tuple(p for p, subject in _PHD_SUBJECT.items() if re.search(r"^" + subject, lowered))
        if phds:
            return phds, _PHD_FAMILY_PREFIXES, True
    bridging = tuple(prefix for prefix, trigger in (("Civil-Engineering-Bridging", CB_TRIGGER),
                                                    ("Mechanical-Engineering-Bridging", MB_TRIGGER),
                                                    ("Architectural-Engineering-Bridging", AB_TRIGGER),
                                                    ("Electrical-Electronic-Engineering-Bridging", EB_TRIGGER))
                     if re.search(trigger, lowered))
    if bridging:
        return bridging, _ENGINEERING_FAMILY_PREFIXES, True
    # Each entry's keyword spans; an entry whose every match lies INSIDE a
    # longer match of another entry is dropped - "business analytics" inside
    # "master in business analytics" is not the Bachelor's Business
    # Analytics track (both entries promote, so the usual promote filter kept
    # both and the track's chunks competed with the Master's).
    spans = {}
    for keywords, prefix, family, promote in _PROGRAM_FAMILIES:
        found = [(m.start(), m.end()) for kw in keywords for m in re.finditer(re.escape(kw), lowered)]
        if found:
            spans[prefix] = found
    def inside_other(prefix):
        return all(any(o_start <= s and e <= o_end and (o_end - o_start) > (e - s)
                       for other, o_spans in spans.items() if other != prefix for o_start, o_end in o_spans)
                   for s, e in spans[prefix])
    matched = [(prefix, family, promote) for keywords, prefix, family, promote in _PROGRAM_FAMILIES
               if prefix in spans and not inside_other(prefix)]
    if not matched:
        return None
    family = matched[0][1]
    same_family = [m for m in matched if m[1] == family]
    if any(promote for _, _, promote in same_family):
        same_family = [m for m in same_family if m[2]]
    return tuple(prefix for prefix, _, _ in same_family), family, same_family[0][2]


def named_programme_labels(text):
    """Programme labels (as _program_label gives them) of the programmes `text`
    names, via the same keywords the reranking uses. Empty if none."""
    detected = _detect_program_prefix(text)
    return {_program_label(prefix) for prefix in detected[0]} if detected else set()


def _rerank_by_program(chunks, detected):
    """Push chunks from the OTHER program in the same ambiguous-name family to
    the back of the list, instead of leaving program disambiguation to
    embedding similarity alone (and, for families marked `promote`, pull the
    named program's own chunks to the front). Everything else keeps its
    original score order."""
    if not detected:
        return chunks
    prefixes, family, promote = detected
    own, preferred, demoted = [], [], []
    for chunk in chunks:
        source = chunk["source"]
        member = _family_member(source, family)
        if member in prefixes:
            (own if promote else preferred).append(chunk)
        elif member is not None:
            demoted.append(chunk)
        else:
            preferred.append(chunk)
    return own + preferred + demoted


def semantic_matches(question, top_k=5):
    embeddings, metadata = get_vector_store()
    model = get_model()

    query_vec = np.array(list(model.embed([expand_query(question)]))[0], dtype=np.float32)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm

    # embeddings are pre-normalized, so a plain dot product is cosine similarity
    scores = embeddings @ query_vec

    # Pull a wider candidate pool than top_k so that _rerank_by_program() below
    # has real alternatives to promote when the top scorer turns out to be from
    # the wrong program - reranking only the already-truncated top_k would have
    # nothing to fall back on.
    pool_size = min(len(scores), max(top_k * 3, 15))
    order = np.argsort(-scores)
    pool_idx = list(order[:pool_size])
    # The named programme's own chunks join the pool even when they rank
    # below it. With 125 documents, other programmes' look-alike pages fill
    # the global top 15: asked "What are the two specialisation tracks in the
    # Master in Computer Science...", the HRM / MAF / MBA plan transcriptions
    # (all "Thesis track ... credit hours" templates) took every slot and no
    # Master CS chunk was in the pool for _demote_other_programmes to keep -
    # the bot answered "not in the material" (2026-12-05 evaluation, Q4).
    # Not for fee questions: their answers come from fee documents (university-
    # wide or the programme's own fee page) and chat.ask()'s fee notes. In a
    # promoted family every added own chunk goes ahead of the university-wide
    # documents - "Which is cheaper, the PhD in Accounting or the PhD in Public
    # Law?" lost the PhD fee transcription to course descriptions and named
    # the dearer one as cheaper (4 of 4).
    named = set() if FEE_QUESTION.search(question) else named_programmes_in(question)
    if named:
        in_pool = set(pool_idx)
        own = [i for i in order if _program_label(metadata[i]["source"]) in named]
        pool_idx += [i for i in own[:pool_size] if i not in in_pool]

    pool = [
        {
            "source": metadata[i]["source"],
            "page": metadata[i]["page"],
            "text": metadata[i]["text"],
            "distance": float(1 - scores[i]),  # keep "distance" naming to match prior behavior (lower = closer)
        }
        for i in pool_idx
    ]

    detected_prefix = _detect_program_prefix(question)
    pool = _rerank_by_program(pool, detected_prefix)
    pool = _demote_other_programmes(pool, question)
    # ...and some of them always reach the context: University-wide pages
    # (Handbook admission / fee sections) out-score a programme's brochure on
    # most questions, and kept stay-in-place in _demote_other_programmes, so
    # BAF's own entry requirements (5% cap) never got in and the answer used
    # the Handbook's Master's-admission "50%" (Q2). Up to
    # _RESERVED_OWN_SLOTS of the top_k slots go to the named programme's
    # best chunks; the rest keep the pool's order.
    if named:
        own = [c for c in pool if _program_label(c["source"]) in named][:_RESERVED_OWN_SLOTS]
        reserved = {id(c) for c in own}
        others = [c for c in pool if id(c) not in reserved][:max(top_k - len(own), 0)]
        keep = reserved | {id(c) for c in others}
        return [c for c in pool if id(c) in keep]
    if undergraduate_only(question):
        pool = [c for c in pool if not _POSTGRADUATE_LABEL.search(_program_label(c["source"]))]
    return pool[:top_k]


_RESERVED_OWN_SLOTS = 3


def named_programmes_in(question):
    """Programme labels the question names - by name (the family keywords,
    every word of a programme's plan label) or by a module code that belongs
    to one programme. Empty if it names none."""
    named = {_program_label(source) for source in get_semester_plan_for_text(question)} | \
        named_programme_labels(question)
    owners = programmes_of_asu_codes(question)
    if len(owners) == 1:
        named |= {_program_label(next(iter(owners)))}
    return named


# Query expansion: the student's words for a few policy topics don't occur in
# the document that answers them, so the question's embedding never gets
# near it. "What is the grading scale ... what percentage is an A?" - the
# Handbook calls it "Grade Classification" and prints a table ("100% - 90%
# Excellent A"); its chunk (mostly about semester postponement) ranked below
# 15 brochure pages and the bot said it wasn't documented (Q5). The matching
# document wording is appended to the text that is EMBEDDED (only - the
# question itself is unchanged everywhere else).
_QUERY_EXPANSIONS = [
    (re.compile(r"\bgrading\b|\bgrade\s+(?:scale|system|classification|boundar\w*|bands?)\b|\bletter\s+grades?\b"
                r"|\bwhat\s+(?:percentage|percent|mark|score)s?\s+(?:is|are|counts?\s+as|gets?|means?)\s+(?:an?\s+)?"
                r"[A-F]\b|\b(?:an?|the)\s+[A-F]\s+grade\b", re.I),
     "Grades and Accumulative Average (GPA). Grade Classification: 100% - 90% Excellent A, 89% - 80% Very Good B, "
     "79% - 70% Good C, 69% - 60% Pass D, Fail F."),
    # British "specialisation" vs the brochures' "specialized tracks"
    (re.compile(r"\bspeciali[sz](?:ation|ations|ed|e)\b", re.I), "specialized tracks; specialization"),
]


def expand_query(question):
    extra = [text for pattern, text in _QUERY_EXPANSIONS if pattern.search(question)]
    return question + ("\n" + "\n".join(extra) if extra else "")


# University-wide documents: never demoted for being "another programme's".
_GENERAL_DOCUMENT_PREFIXES = ("Student-Handbook", "Academic-Calendar", "ADMIN-17", "All-Programmes-Taught",
                              "PhD-Programme-Fees")


def _demote_other_programmes(pool, question):
    """When the question names a programme, move chunks that belong to OTHER
    programmes to the back of the semantic pool (keeping score order within
    each group). University-wide documents (Handbook, calendar, fee/refund
    policies) stay put, and exact-code matches aren't affected - this runs on
    semantic results only.

    The family reranking above only separates similarly-NAMED programmes. With
    46 documents, any programme's page can still out-score the right one: asked
    in Arabic for the Bachelor in Political Science's admission requirements,
    the Accounting and Finance course-description page that describes POL110
    took the slot of the Political Science brochure page holding the entry
    requirements, and the model correctly said it couldn't find them."""
    named_sources = get_semester_plan_for_text(question)
    named = {_program_label(source) for source in named_sources} | named_programme_labels(question)
    # A module code that belongs to ONE programme names that programme: asked
    # "What is ASU_6_PRJ about?" (Civil Bridging's Project), the model blended
    # in Mechanical's old "Project" (ASU_6_PRO) description from a semantic
    # match (3 of 3). Shared codes (ASU_S_APM, ...) name no single programme.
    owners = programmes_of_asu_codes(question)
    if len(owners) == 1 and not named:
        # the code is the only programme signal - and a strong one: other
        # programmes' chunks are dropped, not just demoted (with few strong
        # semantic matches, demoted chunks still reached the 6-chunk context:
        # Mechanical's "Project" descriptions on an ASU_6_PRJ question)
        owner = _program_label(owners.pop())
        return [c for c in pool if c["source"].startswith(_GENERAL_DOCUMENT_PREFIXES)
                or _program_label(c["source"]) == owner]
    if len(owners) == 1:
        named |= {_program_label(owners.pop())}
    if not named:
        return pool
    keep, demoted = [], []
    for chunk in pool:
        source = chunk["source"]
        if source.startswith(_GENERAL_DOCUMENT_PREFIXES) or _program_label(source) in named:
            keep.append(chunk)
        else:
            demoted.append(chunk)
    return keep + demoted


def retrieve(question, top_k=5):
    """Combined retrieval: exact course-code matches first, then
    keyword-guaranteed policy phrases, then semantic matches, de-duplicated
    by (source, page, text)."""
    # ASU_n_XXX matches first: they only fire on an explicit module code or a
    # module title plus its programme's name, so they're the more specific -
    # "Mathematics 1 in BEng (Hons) Mechanical Engineering" also matches the
    # CS programmes' CSC 101 "Mathematics 1", whose chunks filled the context.
    exact = asu_code_matches(question) + exact_code_matches(question)
    # A code shared by two programmes of one family can differ between them:
    # PAC713 is compulsory in the PhD in Accounting but an elective in the PhD
    # in Business Administration. Asked "Is PAC713 compulsory in the PhD in
    # Accounting?", the code matches led with the Business Administration
    # plan's "Elective: PAC713" and left out the Accounting plan's
    # "Compulsory: PAC713". When the question names a programme, its own
    # code matches go first and its family siblings' last (same rule as the
    # semantic results).
    detected = _detect_program_prefix(question)
    if detected and detected[2]:
        exact = _rerank_by_program(exact, detected)
    keyword_guaranteed = (keyword_guaranteed_matches(question) + section_guaranteed_matches(question)
                          + graduation_project_examples(question))

    # De-duplicated by (programme, text), not (file, text): the Master in Law's
    # "-4-8" (ASU's "Study Plan" link) and "-Course-Descriptions" files are the
    # same Course Description content, so every chunk came twice and only ~3
    # distinct chunks reached the model. Identical text in DIFFERENT
    # programmes (the PhDs' shared descriptions, PRL701) is still kept per
    # programme. If semantic duplicates are dropped, fetch more so the model
    # still gets top_k distinct semantic chunks.
    def key(chunk):
        return (_program_label(chunk["source"]), chunk["text"])

    seen = set()
    combined = []
    for chunk in exact:
        if key(chunk) not in seen:
            seen.add(key(chunk))
            combined.append({**chunk, "match_type": "exact"})
    for chunk in keyword_guaranteed:
        if key(chunk) not in seen:
            seen.add(key(chunk))
            combined.append({**chunk, "match_type": "keyword"})
    k = top_k
    while True:
        semantic = [c for c in semantic_matches(question, top_k=k)]
        distinct, keys = [], set()
        for chunk in semantic:
            if key(chunk) not in keys:
                keys.add(key(chunk))
                distinct.append(chunk)
        if len(distinct) >= top_k or len(semantic) < k or k >= top_k * 3:
            break
        k += top_k - len(distinct)
    # A course title that belongs to courses in several programmes, narrowed
    # to the named programme's ("Data Driven Decision Making in the Master in
    # CS" = MCS625, not the MBA's BA603): drop semantic chunks printing the
    # other programme's code - BA603's description, ranked last, still made
    # the context and the answer said the course "is a Business
    # Administration course, not a CS one".
    excluded = codes_named_by_title(question, by_programme=False) - codes_named_by_title(question)
    if excluded:
        distinct = [c for c in distinct
                    if not any(code.replace(" ", "") in c["text"].replace(" ", "") for code in excluded)]
    for chunk in distinct[:top_k]:
        if key(chunk) not in seen:
            seen.add(key(chunk))
            combined.append({**chunk, "match_type": "semantic"})

    return [_stitch_neighbours(chunk) for chunk in combined]


# A programme's entry requirements / career list, for any named programme
# (generalises the per-programme rules in _KEYWORD_GUARANTEED_PHRASES, which
# were added one programme at a time): the 2026-12-05 evaluation found the
# Bachelor in Accounting and Finance's admission cap (Q2), the Bachelor in
# Law's entry requirements (Q3) and BAF's career list (Q8) missing from the
# context although the programme was correctly detected - its brochure page
# simply didn't score into the semantic top 5.
_SECTION_GUARANTEES = [
    (re.compile(r"\b(?:entry|admission|admissions|admit\w*|eligib\w*|apply|applying|applicants?|ielts|toefl|"
                r"enrol\w*\s+requirements?)\b", re.I),
     re.compile(r"(?m)^(?:Entry|Admission|Admissions)\s+Requirements\b")),
    (re.compile(r"\b(?:careers?|jobs?|employment|professions?|occupations?)\b", re.I),
     re.compile(r"(?m)^Career\s+Paths?\b")),
]


# An undergraduate-only concept asked about with no programme named and no
# postgraduate word: "How many credit hours must a student complete before
# registering for the internship or graduation project?" kept answering with
# the MBA's BA698 Thesis ("prerequisite 21 Credit Hours" - the MBA's real
# prerequisite, but a Master's Thesis is not a graduation project) even with a
# note forbidding it (2026-12-05 re-run, Q2). Postgraduate rows are now kept
# out of the context for such questions, and the Bachelor example ASU's
# documents give - CS Graduation Project 1 (CSC 425: CSC241 & 90 credit hours)
# - is put in. The Student Handbook has no graduation-project rule (7.10.1 is
# the internship's 90 credit hours).
_UNDERGRADUATE_CONCEPT = re.compile(r"\b(?:graduation\s+projects?|senior\s+projects?|capstone|internships?|"
                                    r"field\s+training)\b", re.I)
_POSTGRADUATE_WORDS = re.compile(r"\b(?:masters?|master[’']s|mba|ph\.?d|doctora\w*|postgraduate|thesis|theses|"
                                 r"dissertations?)\b", re.I)
_POSTGRADUATE_LABEL = re.compile(r"^(?:Master|PhD)\b")


def undergraduate_only(question):
    return bool(_UNDERGRADUATE_CONCEPT.search(question) and not _POSTGRADUATE_WORDS.search(question)
                and not named_programmes_in(question))


def graduation_project_examples(question):
    if not (undergraduate_only(question) and re.search(r"graduation\s+projects?", question, re.I)):
        return []
    return [c for c in load_all_chunks() if c["source"].startswith("Bachelor-Computer-Science-7-20")
            and "(Prerequisite: CSC241&90 credit hours)" in c["text"]]


# "What degrees / programmes / PhDs are available?" The only list the
# retriever had was a keyword rule pulling the Student Handbook's 5.1 tuition
# table ("Bachelor's / Master's Degree in ..."), which predates the PhDs and
# several newer programmes (Master in Business Analytics, International
# Relations, the CS and Business Administration tracks, the Bridging
# programmes): "what degrees are available?" listed no PhD, and "what phds
# are available to take" named one or two of the four (2026-12-07). The
# catalogue below is built from the programmes that actually have documents
# in the corpus, so a newly ingested programme is listed automatically (by
# its label until it gets a display name here).
_CATALOGUE_NAMES = {
    "Bachelor Computer Science": ("Bachelor", "Bachelor in Computer Science (English)"),
    "Bachelor of Computer Science AI Track": ("Bachelor", "BS Computer Science - Artificial Intelligence track (English)"),
    "Bachelor of Computer Science Cyber Security": ("Bachelor", "BS Computer Science - Cyber Security track (English)"),
    "Bachelor Computer Science Bridging": ("Bachelor", "Bachelor in Computer Science - Bridging Programme (English; for diploma / associate-degree holders)"),
    "Bachelor in Management Information Systems": ("Bachelor", "Bachelor in Management Information Systems (English)"),
    "Bachelor in Accounting and Finance": ("Bachelor", "Bachelor in Accounting and Finance (English)"),
    "Bachelor of Accounting": ("Bachelor", "Bachelor in Accounting (Arabic)"),
    "Bachelor of Business Administration": ("Bachelor", "Bachelor in Business Administration (Arabic)"),
    "Bachelor of Business Administration Business Analytics Track": ("Bachelor", "Bachelor in Business Administration - Business Analytics track (Arabic)"),
    "Bachelor of Business Administration Human Resources Track": ("Bachelor", "Bachelor in Business Administration - Human Resources track (Arabic)"),
    "Bachelor of Political Science": ("Bachelor", "Bachelor in Political Science (Arabic)"),
    "Bachelor of Interior Design": ("Bachelor", "Bachelor in Interior Design (Arabic)"),
    "Bachelor of Graphic Design": ("Bachelor", "Bachelor in Graphic Design (Arabic)"),
    "Bachelor in Law AR": ("Bachelor", "Bachelor in Law (Arabic)"),
    "LLB Hons Law": ("Bachelor", "LLB (Hons) Law (English; Dual Award with London South Bank University)"),
    "BA Hons Business Management": ("Bachelor", "BA (Hons) Business Management (English; Dual Award with LSBU)"),
    "BEng Hons Civil Engineering": ("Bachelor", "BEng (Hons) Civil Engineering (English; Dual Award with LSBU)"),
    "BEng Hons Mechanical Engineering": ("Bachelor", "BEng (Hons) Mechanical Engineering (English; Dual Award with LSBU)"),
    "BEng Hons Architectural Engineering": ("Bachelor", "BEng (Hons) Architectural Engineering (English; Dual Award with LSBU)"),
    "BEng Hons Electrical and Electronic Engineering": ("Bachelor", "BEng (Hons) Electrical and Electronic Engineering (English; Dual Award with LSBU)"),
    "BEng Hons Civil Engineering Bridging": ("Bachelor", "BEng (Hons) Civil Engineering - Bridging (English; Dual Award with LSBU)"),
    "BEng Hons Mechanical Engineering Bridging": ("Bachelor", "BEng (Hons) Mechanical Engineering - Bridging (English; Dual Award with LSBU)"),
    "BEng Hons Architectural Engineering Bridging": ("Bachelor", "BEng (Hons) Architectural Engineering - Bridging (English; Dual Award with LSBU)"),
    "BEng Hons Electrical and Electronic Engineering Bridging": ("Bachelor", "BEng (Hons) Electrical and Electronic Engineering - Bridging (English; Dual Award with LSBU)"),
    "Master Computer Science": ("Master", "Master in Computer Science (English)"),
    "Master in Business Analytics": ("Master", "Master in Business Analytics (English)"),
    "Master in Business Administration": ("Master", "Master in Business Administration (MBA) (Arabic)"),
    "Master in Human Resources Management": ("Master", "Master in Human Resources Management (Arabic)"),
    "Master of Accounting and Finance": ("Master", "Master of Accounting and Finance (Arabic)"),
    "Master in Political Science": ("Master", "Master in Political Science (Arabic)"),
    "Master in International Relations": ("Master", "Master in International Relations (Arabic)"),
    "Master in Law": ("Master", "Master in Law (Arabic)"),
    "Master in Commercial Law": ("Master", "Master in Commercial Law (Arabic)"),
    "PhD in Business Administration": ("PhD", "PhD in Business Administration (Arabic)"),
    "PhD in Accounting": ("PhD", "PhD in Accounting (Arabic)"),
    "PhD in Public Law": ("PhD", "PhD in Public Law (Arabic)"),
    "PhD in Private Law": ("PhD", "PhD in Private Law (Arabic)"),
}
_LEVEL_ORDER = ("Bachelor", "Master", "PhD")
# a "list the programmes" question (the Handbook keyword rule's wording, plus
# plural levels: "what phds / masters / bachelor's degrees are available")
# (plural nouns only in the first branch: "What is the PhD in Accounting?" is
# not a list question; "what phds / which programmes" is)
ENUMERATION_QUESTION = re.compile(
    r"\bmajors\b"
    r"|\b(?:what|which|list|all|how\s+many)\b[^.?!]{0,30}\b(?:programs|programmes|degrees|phds|ph\.?d\.?s|doctorates|"
    r"masters|master['’]?s\s+(?:programs|programmes|degrees)|bachelors|bachelor['’]?s\s+(?:programs|programmes|degrees)|"
    r"specializations|specialisations)\b"
    r"|\b(?:programs?|programmes?|degrees?|phds?|ph\.?d\.?s|doctorates?|masters|bachelors)\b[^.?!]{0,25}"
    r"\b(?:available|offered|offer|exist|are\s+there)\b"
    # overview phrasings the first version missed (structural review, 2026-12-07): "Tell me about
    # postgraduate study options at ASU" got "...offered through a Master's degree in Computer Science"
    # (the GP2-era scope), "Show me everything ASU offers" got one Bridging programme
    r"|\bpostgraduate\b[^.?!]{0,40}\b(?:options?|stud(?:y|ies)|programs?|programmes?|degrees?)\b"
    r"|\b(?:study|studies|degree|programme|program)\s+options\b"
    r"|\boptions\b[^.?!]{0,40}\b(?:after|continue|further|next)\b|\b(?:after|continue|further)\b[^.?!]{0,60}\boptions\b"
    r"|\b(?:everything|all)\b[^.?!]{0,25}\b(?:asu|the\s+university)\b[^.?!]{0,15}\boffers?\b"
    r"|\b(?:asu|the\s+university|you)\s+offers?\b[^.?!]{0,30}\b(?:degrees|programs|programmes|phds|doctoral|"
    r"doctorates?|master['’]?s\s+(?:degrees|programs|programmes))\b"
    r"|\b(?:can|could)\s+i\s+(?:do|study|take|pursue|get|enrol\w*\s+(?:in|on))\s+an?\s+(?:phd|ph\.?\s?d|doctorate|"
    r"master['’]?s?)\b(?!\s+(?:in|of)\b)", re.I)


def _catalogue_level(label):
    if label in _CATALOGUE_NAMES:
        return _CATALOGUE_NAMES[label]
    level = "PhD" if label.startswith("PhD") else "Master" if label.startswith("Master") else "Bachelor"
    return level, label


def programme_catalogue():
    """{level: [display names]} for every programme with documents in the corpus."""
    labels = {_program_label(c["source"]) for c in load_all_chunks()
              if not c["source"].startswith(_GENERAL_DOCUMENT_PREFIXES)}
    catalogue = {level: [] for level in _LEVEL_ORDER}
    for label in sorted(labels):
        level, name = _catalogue_level(label)
        catalogue[level].append(name)
    return catalogue


def levels_asked(question):
    """The degree levels an enumeration question asks about (all three if none)."""
    # "...continue my studies after my master's" - the next level up
    if re.search(r"\bafter\s+(?:my|a|the)\s+master", question, re.I):
        return ["PhD"]
    if re.search(r"\bafter\s+(?:my|a|the)\s+(?:bachelor|undergraduate|degree)", question, re.I):
        return ["Master", "PhD"]
    levels = []
    if re.search(r"\bbachelor|\bundergraduate|\bLLB\b|\bBEng\b", question, re.I):
        levels.append("Bachelor")
    if re.search(r"\bmaster|\bMBA\b|\bpostgraduate", question, re.I):
        levels.append("Master")
    if PHD_WORDS.search(question) or re.search(r"\bpostgraduate", question, re.I):
        levels.append("PhD")
    return levels or list(_LEVEL_ORDER)


def section_guaranteed_matches(question):
    """Chunks of the programme(s) the question names that hold the section it
    asks about (entry requirements, career paths)."""
    named = named_programmes_in(question)
    if not named:
        return []
    out = []
    for trigger, heading in _SECTION_GUARANTEES:
        if trigger.search(question):
            out += [c for c in load_all_chunks()
                    if not c["source"].startswith(_GENERAL_DOCUMENT_PREFIXES)
                    and _program_label(c["source"]) in named and heading.search(c["text"])]
    return out


# Chunk boundaries cut lists away from their headings. The Handbook's
# internship rule "7.10.1 Eligibility Requirements / 1. Students must have
# completed 90 credit hours" ends one chunk; the retrieved chunk began
# "plan. 3. Students at risk ..." - the model filled the gap with two
# programmes' course rows (Q1). The Handbook's MASTER admission list ("...
# does not exceed 50% of the total number of students") began mid-list with
# no "Master's" heading, so it read as a general rule (Q2). The CS Bridging
# brochure's last entry requirement ("must have obtained an IELTS score of
# 5.0 ...") is a 272-character chunk of its own that was never retrieved (Q7).
# So a retrieved chunk that starts mid-sentence gets the previous chunk's
# text from its last heading, and one whose sentence runs on into the next
# chunk gets that continuation. (Fixing this in build_chunks.py would change
# almost every chunk - see CLAUDE.md.)
_HEADING_LINE = re.compile(r"(?m)^(?:\d+(?:\.\d+)+\.?[ \t]+[A-Z][^\n]{2,80}|[A-Z][A-Za-z’'&/(),\- ]{2,60}:?)$")
_STITCH_BEFORE_MAX, _STITCH_AFTER_MAX = 900, 600
_chunk_index_cache = None


def _chunk_neighbours():
    global _chunk_index_cache
    if _chunk_index_cache is None:
        chunks = load_all_chunks()
        _chunk_index_cache = {(c["source"], c["page"], c["text"]): i for i, c in enumerate(chunks)}
    return _chunk_index_cache


def _continues(prev, chunk):
    """True when `chunk` carries on from `prev` without a break: build_chunks
    cut a too-long paragraph at a space (no overlap - the case _rejoin_chunks
    rejoins with a space), or the chunk opens mid-sentence. The Handbook's
    grade table was cut mid-row - "... 59% - 50% Poor E / Below 50%" | "Fail F
    / The following table ... Master's Programme" - so the Master's half
    reached the model without the Bachelor's half (Q5)."""
    if not prev or not chunk or prev["source"] != chunk["source"]:
        return False
    text = chunk["text"]
    if prev["page"] == chunk["page"]:
        tail = prev["text"][-_CHUNK_OVERLAP:].lstrip()
        if not (tail and text.startswith(tail)):
            return True  # cut inside a paragraph
        # a paragraph boundary: the chunk opens with the previous chunk's
        # overlap tail (itself mid-sentence) - look past it
        text = text[len(tail):]
    # ... or it opens partway through a numbered / lettered list ("3. ...",
    # "c) ..."): the list's heading is in the previous chunk. The Handbook's
    # Dual Award degree bands ("4.5.6.1 Grades ... all bachelor's degrees with
    # honours ... First class: 70%+") sit under "4.5.6 Academic Programme -
    # The University offers in collaboration with the Partner (LSBU) ... 1. BEng
    # ... 2. BEng ..." at the end of p.40; the p.41 chunk began "3. BEng (Hons)
    # Mechanical Engineering (Dual Award)", so the bands read as university-
    # wide and "What is the GPA classification needed for 'Excellent-Honours'?"
    # got "70% (First Class)" instead of 4.4.4's 92% (2026-12-05 re-run, Q49).
    if re.match(r"\s*(?:[2-9]|[1-9]\d)\.\s|\s*[b-z]\)\s", text):
        return True
    return text.lstrip()[:1].islower()


def _stitch_neighbours(chunk):
    chunks = load_all_chunks()
    i = _chunk_neighbours().get((chunk["source"], chunk["page"], chunk["text"]))
    if i is None:
        return chunk
    text = chunk["text"]
    before = after = ""
    prev = chunks[i - 1] if i > 0 else None
    if _continues(prev, chunk):
        tail = prev["text"][-_CHUNK_OVERLAP:].lstrip()
        if tail and text.startswith(tail):
            text = text[len(tail):].lstrip()
        window = prev["text"][-_STITCH_BEFORE_MAX:]
        headings = list(_HEADING_LINE.finditer(window))
        start = headings[-1].start() if headings else window.find("\n") + 1
        before = window[start:].rstrip() + "\n"
    nxt = chunks[i + 1] if i + 1 < len(chunks) else None
    if _continues(chunk, nxt):
        cont = nxt["text"][:_STITCH_AFTER_MAX]
        heading = _HEADING_LINE.search(cont)
        after = " " + (cont[:heading.start()] if heading else cont).rstrip()
    if not (before or after):
        return chunk
    return {**chunk, "text": before + text + after}
