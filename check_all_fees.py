"""Fee answers for EVERY ingested programme, checked figure by figure.

    python check_all_fees.py          # deterministic checks only (no API calls)
    python check_all_fees.py --live   # also asks the model (needs GROQ_API_KEY), 2 runs each

Why: fee answers were only checked programme by programme as they broke
(LLB / MIS / BAF, then the Bachelor's Handbook rates, then the PhDs). This
asks every programme's fee question and does not accept a number just
because it appears: each figure in an answer (BD amounts, percentages,
credit-hour counts) is traced to a source line.

  own        - in a fee-document line naming THIS programme (fee table
               transcription, Handbook §5.1, ADMIN-17 §5, PhD fee
               transcription), or its own brochure's credit hours
  general    - in a university-wide section (other fees, discounts,
               summer rate, fee-table notes) - fine to quote
  BORROWED   - only in OTHER programmes' fee lines
  UNTRACEABLE- in no fee source at all (calculated or invented)

Deterministic part (the two-way check): every figure the fee sources are
parsed into is checked against the PDFs' own text layers, and the
transcribed fee table against its PDF page in both directions; Handbook and
ADMIN-17 must agree with each other and with the programmes' brochures.

Programmes have a status: "confirmed" (must give the listed figures),
"not documented" (must say so, nothing borrowed), "unchecked" (anything
borrowed / untraceable is reported). Findings that are known and reported
to Omar are in KNOWN_FINDINGS: they print as KNOWN (not silently) and
don't fail the run; any other finding fails. Remove an entry once fixed.
"""
import json
import os
import re
import sys

import retrieve as r

failures = []
known_seen = []
findings = []  # (programme, kind, figure, answer)

PDF_DIR = "data/pdfs"
FEE_TABLE_PDF = "All-Programmes-Taught-in-English2.pdf"
ADMIN17_PDF = "ADMIN-17-Collection-Fees-and-Refund-Policy-VERSION-7.pdf"
HANDBOOK_PDF = "Student-Handbook_English-Corrected.pdf"


def check(condition, message):
    print(("  ok    " if condition else "  FAIL  ") + message)
    if not condition:
        failures.append(message)


def _doc(prefix):
    return "\n".join(d["text"] for d in r._document_texts() if d["source"].startswith(prefix))


def _num(text):
    """'2,781' / '6 240' / '92.700' -> '2781' / '6240' / '92.7'."""
    text = re.sub(r"[\s,   ]", "", text)
    return text.rstrip("0").rstrip(".") if "." in text else text


_N = r"\d{1,3}(?:[,    ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def figures(text):
    """{'bd': {...}, 'pct': {...}, 'hours': {...}} of the figures in `text`."""
    text = text.translate(_ARABIC_DIGITS)
    bd = {_num(a or b) for a, b in re.findall(rf"({_N})\s*(?:BD|BHD|دينار|د\.ب)|(?:BD|BHD)\s*({_N})", text)}
    pct = {_num(m) for m in re.findall(rf"({_N})\s*(?:%|٪|percent)", text)}
    hours = {_num(m) for m in re.findall(rf"({_N})[\s-]*(?:credit[\s-]*hours?|ساعة)", text, re.I)}
    return {"bd": bd, "pct": pct, "hours": hours}


def _merge(*sets):
    out = {"bd": set(), "pct": set(), "hours": set()}
    for s in sets:
        for k in out:
            out[k] |= s[k]
    return out


# ---------------------------------------------------------------- sources
def fee_table_lines():
    return [l.strip() for l in _doc("All-Programmes-Taught-in-English").splitlines() if l.strip()]


def handbook_rows():
    """Handbook §5.1 rows: [(name, rate BD, credit hours)] and §5.1.4
    [(name, CATS, annual BHD)]."""
    text = _doc("Student-Handbook")
    start = text.rfind("5.1 Tuition")
    section = text[start:text.find("5.2 Other Fees", start)]
    rows, dual = [], []
    for m in re.finditer(r"(?m)^\s*\d+\.\s+(.+?)\s+([\d.]+)\s+(\d+)\s*$", section):
        name, a, b = m.group(1).strip(), m.group(2), m.group(3)
        (dual if name.startswith("Bachelor of ") else rows).append((name, _num(a), _num(b)))
    return rows, dual


def admin17_rows():
    """ADMIN-17 §5 rows [(English name, rate BD, credit hours)]: the Arabic
    and English names sit on the lines around "ب .د <rate> <hours>"."""
    lines = _doc("ADMIN-17").splitlines()
    rows = []
    for i, line in enumerate(lines):
        m = re.search(r"ب\s*\.د\s*([\d.]+)\s+(\d+)", line)
        if not m:
            continue
        rest = line[m.end():]
        name = re.sub(r"^\s*\d+\s*", "", rest).strip()
        if not re.search(r"[A-Za-z]", name):
            name = next((l.strip() for l in lines[i + 1:i + 3] if re.search(r"[A-Za-z]{3}", l)), "")
        rows.append((name, _num(m.group(1)), _num(m.group(2))))
    return rows


def general_figures():
    """University-wide fee figures any answer may quote."""
    handbook = _doc("Student-Handbook")
    a = handbook.rfind("5.2 Other Fees")
    b = handbook.rfind("7 The Directorate")
    admin = _doc("ADMIN-17")
    fee_notes = _doc("All-Programmes-Taught-in-English")
    fee_notes = fee_notes[fee_notes.find("Notes:"):]
    return _merge(figures(handbook[a:b]), figures(admin[admin.find("6. Other Fees"):]), figures(fee_notes))


# ------------------------------------------------------------ programmes
# name, question, status, fee-table line pattern, Handbook name, ADMIN-17
# name, own-documents source prefix (brochure credit hours), required
# figures (confirmed), parent programme (a track / Bridging programme the
# fee documents don't list by name)
P = []


def programme(name, status, table=None, handbook=None, admin=None, docs=None, required=(), parent=None, question=None,
              fee_doc=None, forbidden=()):
    P.append(dict(name=name, status=status, table=table, handbook=handbook, admin=admin, docs=docs,
                  required=list(required), parent=parent, fee_doc=fee_doc, forbidden=list(forbidden),
                  question=question or f"How much does the {name} cost?"))


BENG_TIERS = ["7560", "5670", "6048", "6426", "6480", "4860", "5184", "5508"]
DUAL_TIERS = ["6240", "4680", "4992", "5304", "5760", "4320", "4608", "4896"]
programme("LLB (Hons) Law", "confirmed", r"LLB \(Hons\) Law", "Bachelor of Law", "LLB (Hons) Law", "LLB-Hons-Law", DUAL_TIERS)
programme("BA (Hons) Business Management", "confirmed", r"BA \(Hons\) Business Management", "Bachelor of Business Management",
          "BA (Hons) Business Management", "BA-Hons-Business-Managment", DUAL_TIERS)
programme("Bachelor in Computer Science", "confirmed", r"Bachelor in Computer Science", "Bachelor’s Degree in Computer Sciences",
          "Bachelor in Computer Science", "Bachelor-Computer-Science-1", ["2781", "973.35", "2363.85", "1181.925", "2572.425"])
programme("Bachelor in Management Information Systems", "confirmed", r"Bachelor in Management Information Systems",
          "Bachelor’s Degree in Management Information Systems", "Bachelor in Management Information Systems",
          "Bachelor-in-Management-Information-Systems", ["2781", "1946.7"])
programme("Bachelor in Accounting and Finance", "confirmed", r"Bachelor in Accounting and Finance",
          "Bachelor’s Degree in Accounting and Finance Sciences", "Bachelor in Accounting and Finance Sciences",
          "Bachelor-in-Accounting-and-Finance", ["2781", "2363.85"])
programme("Master in Computer Science", "confirmed", r"Master in Computer Science", "Master’s Degree in Computer Science",
          "Master in Computer Science", "Master-Computer-Science", ["2595.6"],
          fee_doc="Master-Computer-Science-Fees")  # its own Fees tab: + 250 BD registration, 20% / 10%
# Master in Law (added 2026-12-05): its own Fees tab - same tuition as the
# Master in CS, no scholarships (the 20% / 10% is checked in
# check_master_in_law.py)
programme("Master in Law", "confirmed", None, "Master’s Degree in Law", "Master in Law (Public Law Track",
          "Master-in-Law", ["144.2", "2595.6"], fee_doc="Master-in-Law-Fees")
# Master in Business Administration (added 2026-12-05): its own Fees tab (=
# the Master in Law's); must not get the Bachelor's 92.7 BD
programme("Master in Business Administration", "confirmed", None, "Master’s Degree in Business Administration",
          "Master in Business Administration", "Master-in-Business-Administration", ["144.2", "2595.6"],
          forbidden=["92.7"], fee_doc="Master-in-Business-Administration-Fees")
# Master in Business Analytics (added 2026-12-05): its own Fees tab (Master
# CS's structure, 20% / 10%); must not get the Bachelor track's 2,781 BD
programme("Master in Business Analytics", "confirmed", docs="Master-in-Business-Analytics", required=["2595.6"],
          forbidden=["2781"], fee_doc="Master-in-Business-Analytics-Fees")
# Master in International Relations (added 2026-12-05): its own Fees tab
# (screenshot cut off before the summer line - the fee table's Master-wide
# summer note is attached)
programme("Master in International Relations", "confirmed", docs="Master-in-International-Relations",
          required=["2595.6"], fee_doc="Master-in-International-Relations-Fees")
# Master in Commercial Law (added 2026-12-05): its own Fees tab (= the Master
# in Law's: no scholarships)
programme("Master in Commercial Law", "confirmed", None, "Master’s Degree in Commercial Law", "Master in Commercial Law",
          "Master-in-Commercial-Law", ["144.2", "2595.6"], fee_doc="Master-in-Commercial-Law-Fees")
# Master of Accounting and Finance (added 2026-12-05): its own Fees tab (20% /
# 10%); must not get the Bachelor in Accounting and Finance's 2,781 BD
programme("Master of Accounting and Finance", "confirmed", None, "Master’s Degree in Accounting and Finance Sciences",
          "Master in Accounting and Finance Sciences", "Master-of-Accounting-and-Finance", ["144.2", "2595.6"],
          forbidden=["2781"], fee_doc="Master-of-Accounting-and-Finance-Fees")
# Master in Political Science (added 2026-12-05): its own Fees tab (20% / 10%);
# must not get the Bachelor in Political Science's 92.7 BD
programme("Master in Political Science", "confirmed", None, "Master’s Degree in Political Sciences",
          "Master in Political Science", "Master-of-Political-Science", ["144.2", "2595.6"],
          forbidden=["92.7"], fee_doc="Master-of-Political-Science-Fees")
# Master in Human Resources Management (added 2026-12-05): its own Fees tab
# (no scholarships); must not get the Bachelor's HR track's 92.7 / 2,781 BD
programme("Master in Human Resources Management", "confirmed", None, "Master’s Degree in Human Resources Management",
          "Master in Human Resources Management", "Master-in-Human-Resources-Management", ["144.2", "2595.6"],
          forbidden=["92.7", "2781"], fee_doc="Master-in-Human-Resources-Management-Fees")
for phd, final in (("PhD in Business Administration", "18900"), ("PhD in Accounting", "18900"),
                   ("PhD in Public Law", "18630"), ("PhD in Private Law", "18630")):
    programme(phd, "confirmed", docs=phd.replace(" ", "-"), required=[final])
for beng in ("Civil", "Mechanical", "Architectural", "Electrical and Electronic"):
    programme(f"BEng (Hons) {beng} Engineering", "unchecked", r"College of Engineering", f"Bachelor of Engineering in {beng.split()[0]}",
              f"BEng (Hons) {beng} Engineering", "BEng-Hons-" + {"Architectural": "Architactural"}.get(beng, beng.split()[0]))
    programme(f"BEng (Hons) {beng} Engineering (Bridging)", "not documented",
              docs={"Civil": "Civil-Engineering-Bridging", "Mechanical": "Mechanical-Engineering-Bridging",
                    "Architectural": "Architectural-Engineering-Bridging",
                    "Electrical and Electronic": "Electrical-Electronic-Engineering-Bridging"}[beng])
for name, handbook, admin, docs in (
        ("Bachelor in Accounting", "Bachelor’s Degree in Accounting", "Bachelor in Accounting", "Bachelor-of-Accounting"),
        ("Bachelor in Law", "Bachelor’s Degree in Law", "Bachelor in Law", "Bachelor-in-Law-AR"),
        ("Bachelor in Interior Design", "Bachelor’s Degree in Interior Design", "Bachelor in Interior Design", "Bachelor-of-Interior-Design"),
        ("Bachelor in Graphic Design", "Bachelor’s Degree in Graphic Design", "Bachelor in Graphic Design", "Bachelor-of-Graphic-Design"),
        ("Bachelor in Political Science", "Bachelor’s Degree in Political Sciences", "Bachelor in Political Sciences",
         "Bachelor-of-Political-Science"),
        ("Bachelor of Business Administration", "Bachelor’s Degree in Business Administration", "Bachelor in Business Administration",
         "Bachelor-of-Business-Administration")):
    programme(name, "unchecked", None, handbook, admin, docs)
# their own Fees tabs (website screenshots, transcribed 2026-12-05) - the
# figures equal the parent's general rate, but must come from these pages
programme("Business Analytics track of the Bachelor of Business Administration", "confirmed", docs="Business-Analytics-Track",
          parent="Bachelor of Business Administration", fee_doc="Business-Analytics-Track-Fees", required=["2781"])
programme("Human Resources track of the Bachelor of Business Administration", "confirmed", docs="Human-Resources-Track",
          parent="Bachelor of Business Administration", fee_doc="Human-Resources-Track-Fees", required=["2781"])
# the Master in CS's 144.2 BD / 2,595.6 BD were once given as the AI track's
# fees; 144.2 BD is also the fee table's Master summer rate ("general"), so
# it's forbidden here explicitly
programme("BS Computer Science Cyber Security track", "unchecked", docs="BS-CS-cyber-security-track",
          parent="Bachelor in Computer Science", forbidden=["144.2", "2595.6"])
programme("BS Computer Science AI track", "unchecked", docs="BS-in-Computer-science-AI-track", parent="Bachelor in Computer Science",
          forbidden=["144.2", "2595.6"])
# its own, different table: 3,059.1 BD per year for Years 3 and 4 - the
# general programme's 2,781 BD per year (quoted before the page was
# ingested) must not appear
programme("Computer Science Bridging Programme", "confirmed", docs="Bachelor-Computer-Science-Bridging",
          parent="Bachelor in Computer Science", fee_doc="Bachelor-Computer-Science-Bridging-Fees",
          required=["3059.1"], forbidden=["2781"])

# Findings reported to Omar 2026-12-04 (bucket 3) - printed as KNOWN, not
# failed. (programme, kind) -> what it is. Remove once fixed.
# (The Business Analytics / Human Resources tracks and CS Bridging were here
# - quoting their parent programme's figures - until their own fee pages
# were ingested on 2026-12-05; now enforced as "confirmed".)
# (CS's "15 BD" unit slip, 3 of 9, was here until the fee note said to
# write scholarship rates as percentages - 0 of 10 after, 2026-12-05.)
KNOWN_FINDINGS = {}


def own_figures(p, with_docs=True):
    lines = []
    if p["table"]:
        lines += [l for l in fee_table_lines() if re.search(p["table"], l) and not l.startswith("Notes")]
    if p["name"].startswith("PhD"):
        lines += [l for l in _doc("PhD-Programme-Fees").splitlines() if l.startswith(p["name"] + " - ")]
    if p["fee_doc"]:
        lines += [l for l in _doc(p["fee_doc"]).splitlines() if " - " in l and not l.startswith("Note")]
    rows, dual = handbook_rows()
    own = figures("\n".join(lines))
    for name, a, b in rows:
        if p["handbook"] and name == p["handbook"]:
            own["bd"].add(a); own["hours"].add(b)
    for name, cats, annual in dual:
        if p["handbook"] and name.startswith(p["handbook"]):
            own["bd"].add(annual)  # the Handbook's (older) annual fee - a real source figure
    for name, rate, hours in admin17_rows():
        if p["admin"] and name.startswith(p["admin"]) and not (p["admin"] == "Bachelor in Accounting" and "Finance" in name):
            own["bd"].add(rate); own["hours"].add(hours)
    if p["docs"] and with_docs:
        own["hours"] |= figures(_doc(p["docs"]))["hours"]
    return own


def all_programme_figures(exclude):
    out = {"bd": set(), "pct": set(), "hours": set()}
    for p in P:
        if p["name"] != exclude:
            out = _merge(out, own_figures(p))
    return out


# ---------------------------------------------------------- deterministic
def _pdf_text(filename, pages=None):
    import pdfplumber
    with pdfplumber.open(os.path.join(PDF_DIR, filename)) as pdf:
        return "\n".join((pg.dedupe_chars().extract_text() or "") for i, pg in enumerate(pdf.pages, 1)
                         if pages is None or i in pages)


def deterministic():
    print("Two-way: fee table transcription vs its PDF text layer")
    pdf = _pdf_text(FEE_TABLE_PDF)
    ours = _doc("All-Programmes-Taught-in-English")
    for label, pat in (("BD amounts", rf"(\d+(?:\.\d+)?)\s*BD"), ("percentages", r"(\d+(?:\.\d+)?)\s*%")):
        a, b = {_num(x) for x in re.findall(pat, pdf)}, {_num(x) for x in re.findall(pat, ours)}
        check(not (a - b), f"{label}: nothing in the PDF missing from the transcription {sorted(a - b) or ''}")
        check(not (b - a), f"{label}: nothing in the transcription missing from the PDF {sorted(b - a) or ''}")

    print("Two-way: parsed Handbook / ADMIN-17 rows vs the PDFs' text layers")
    rows, dual = handbook_rows()
    admin = admin17_rows()
    check(len(rows) == 16 and len(dual) == 6, f"Handbook §5.1: 16 rate rows + 6 Dual Award rows parsed (got {len(rows)} + {len(dual)})")
    check(len(admin) == 22, f"ADMIN-17 §5: 22 programme rows parsed (got {len(admin)})")
    hb_pdf = _num_set(_pdf_text(HANDBOOK_PDF, range(40, 60)))
    ad_pdf = _num_set(_pdf_text(ADMIN17_PDF))
    check(all({a, b} <= hb_pdf for _, a, b in rows + dual), "every Handbook figure is in the Handbook PDF's text layer")
    check(all({a, b} <= ad_pdf for _, a, b in admin), "every ADMIN-17 figure is in the ADMIN-17 PDF's text layer")
    check(all(n for n, _, _ in admin), "every ADMIN-17 row has an English programme name")

    print("Sources agree with each other")
    hb = {n.replace("Bachelor’s Degree in ", "").rstrip("s"): (a, b) for n, a, b in rows if n.startswith("Bachelor")}
    ad = {n.replace("Bachelor in ", "").replace(" Sciences", "").rstrip("s"): (a, b) for n, a, b in admin if n.startswith("Bachelor in")}
    for key in sorted(set(hb) | set(ad)):
        hk = next((k for k in hb if k.startswith(key) or key.startswith(k)), None)
        check(hk is not None and hb[hk] == ad.get(key, hb.get(hk)), f"Handbook = ADMIN-17 for Bachelor in {key}: {hb.get(hk)} / {ad.get(key)}")
    for p in P:
        if p["docs"] and (p["handbook"] or p["admin"] or p["table"]) and not p["name"].startswith("PhD"):
            fee_hours = own_figures(p, with_docs=False)["hours"]
            docs = _doc(p["docs"])
            own_docs = figures(docs)["hours"] | {_plan_total(docs)}
            check(fee_hours and fee_hours <= own_docs,
                  f"{p['name']}: fee documents' credit hours {sorted(fee_hours)} are in its own documents")

    print("Own fee pages (website transcriptions): arithmetic")
    for track in ("Business-Analytics-Track-Fees", "Human-Resources-Track-Fees"):
        f = figures(_doc(track))
        check({"92.7", "1390.5", "2781"} <= f["bd"] and round(92.7 * 15, 2) == 1390.5 and 1390.5 * 2 == 2781
              and {"30", "15"} <= f["pct"], f"{track}: 92.7 x 15 = 1,390.5 per semester, x 2 = 2,781; 30% / 15% tiers")
    check(figures(_doc("Business-Analytics-Track-Fees"))["bd"] == figures(_doc("Human-Resources-Track-Fees"))["bd"],
          "the two tracks' pages have identical figures")
    f = figures(_doc("Bachelor-Computer-Science-Bridging-Fees"))
    check({"3059.1", "278.1", "236.39", "194.7", "834.3"} <= f["bd"] and "2781" not in f["bd"]
          and round(33 * 92.7, 2) == 3059.1 and round(3 * 92.7, 2) == 278.1 and round(9 * 92.7, 2) == 834.3
          and round(278.1 * 0.85, 2) == 236.39 and round(278.1 * 0.7, 1) == 194.7,
          "CS Bridging: 33 x 92.7 = 3,059.1; 3 x 92.7 = 278.1 (-15% = 236.39, -30% = 194.7); 9 x 92.7 = 834.3; no 2,781")

    f = figures(_doc("Master-Computer-Science-Fees"))
    check({"144.2", "1297.8", "2595.6", "250", "125"} <= f["bd"] and {"20", "10"} <= f["pct"]
          and round(144.2 * 9, 2) == 1297.8 and round(1297.8 * 2, 2) == 2595.6,
          "Master CS page: 144.2 x 9 = 1,297.8 per semester, x 2 = 2,595.6 (= the fee table); 250 / 125 BD; 20% / 10%")

    print("Every programme has a fee source (or is expected not to)")
    for p in P:
        own = own_figures(p)
        has = bool(own["bd"])
        if p["status"] == "not documented" or (p["parent"] and not p["fee_doc"]):
            check(not has, f"{p['name']}: no fee figures of its own (status: {p['status']}"
                  + (f", parent {p['parent']}" if p["parent"] else "") + ")")
        else:
            check(has, f"{p['name']}: has its own fee figures {sorted(own['bd'], key=float)[:6]}")
            missing = [f for f in p["required"] if f not in own["bd"]]
            check(not missing, f"{p['name']}: required figures are in its sources {missing or ''}")


def _num_set(text):
    # plain numbers: table cells like "180 150" must not read as 180,150
    return {_num(m) for m in re.findall(r"\d+(?:\.\d+)?", text)}


def _num_set_loose(text):
    return {_num(m) for m in re.findall(_N, text)}


def _plan_total(text):
    """Sum of a study plan's semester headers ("First Year — First Semester
    (9 Credit Hours)"), each distinct header once - for programmes whose
    documents print no overall total (Master in Computer Science)."""
    headers = {}
    for m in re.finditer(r"(?im)^(.*?\bsemester)\s*\((\d+)\s*credit hours\)", text):
        key = re.sub(r"[^a-z]", "", m.group(1).lower())
        headers[key] = int(m.group(2))
    return str(sum(headers.values())) if headers else None


# ------------------------------------------------------------------- live
NOT_DOCUMENTED = re.compile(r"not (?:been )?(?:listed|included|available|provided|stated|specified|given|in the)|"
                            r"isn['’]?t (?:listed|included|in)|do(?:es)? not (?:include|list|contain|provide|give|specify)|"
                            r"do(?:es)? not have (?:a |any )?(?:specific |separate )?(?:fee|tuition|cost)|"
                            r"no (?:fee|tuition|cost)|contact (?:the )?ASU|غير (?:مذكور|متوفر|متاح)", re.I)


# a sentence that quotes a figure AS another programme's - allowed
# (MENTIONED): "...refer to the regular four-year BEng programmes, not to
# the Bridging programme", "...the general Bachelor's Degree in Computer
# Sciences (92.7 BD) and the Master's (144 BD), but they do not break down
# costs by track"
_AS_OTHERS = re.compile(r"four[\s‑-]*year|4[\s‑-]*year|regular|not (?:to|for) the|other programmes?|general|"
                        r"as a whole|not (?:separately )?(?:listed|broken)|do(?:es)? not break|parent", re.I)


def classify(p, answer):
    """[(kind, figure)] for every figure in `answer` that isn't the programme's
    own or university-wide."""
    got = figures(answer)
    own, general = own_figures(p), general_figures()
    parent = own_figures(next(q for q in P if q["name"] == p["parent"])) if p["parent"] else None
    others = all_programme_figures(p["name"])
    bad = []
    for unit in ("bd", "pct", "hours"):
        for f in sorted(got[unit]):
            if f in own[unit]:
                continue
            # before "general": 92.7 BD is also the fee table's university-wide
            # summer rate, but a track / Bridging answer quoting it as ITS fee
            # is using the parent programme's line
            if parent and f in parent[unit]:
                # quoted AS the parent programme's ("rates for the general
                # Bachelor's Degree in Computer Sciences (92.7 BD) ... do not
                # break out the AI track") - allowed, like MENTIONED below
                sentence = next((s for s in re.split(r"(?<=[.!?])\s+", answer.translate(_ARABIC_DIGITS))
                                 if f in _num_set_loose(s)), "")
                if _AS_OTHERS.search(sentence):
                    bad.append(("MENTIONED", f"{f} {unit} (as the parent programme's)"))
                else:
                    bad.append(("PARENT", f"{f} {unit}"))
            elif f in general[unit]:
                continue
            elif unit == "bd" and (f in own["pct"] or f in general["pct"]):
                bad.append(("UNIT", f"{f} BD (a percentage in the source)"))
            elif f in others[unit]:
                # quoted AS another programme's figure ("7,560 BD ... refer to the
                # regular four-year BEng programmes, not to the Bridging
                # programme") - the Bridging stopgap note itself names them
                sentence = next((s for s in re.split(r"(?<=[.!?])\s+", answer.translate(_ARABIC_DIGITS))
                                 if f in _num_set_loose(s)), "")
                if _AS_OTHERS.search(sentence):
                    bad.append(("MENTIONED", f"{f} {unit} (as another programme's)"))
                else:
                    bad.append(("BORROWED", f"{f} {unit}"))
            elif unit == "hours" and f in {"54", "18"} | others["hours"]:
                bad.append(("BORROWED", f"{f} {unit}"))
            else:
                bad.append(("UNTRACEABLE", f"{f} {unit}"))
    return bad


def live(runs=2):
    from dotenv import load_dotenv
    from groq import Groq
    import chat
    load_dotenv()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    print(f"Live fee answers ({runs} runs each)")
    for p in P:
        for run in range(runs):
            answer = chat.ask(p["question"], client)[0]
            bad = classify(p, answer)
            digits = re.sub(r"[\s,   ]", "", answer.translate(_ARABIC_DIGITS)).replace("92.700", "92.7")
            missing = [f for f in p["required"] if f not in digits]
            for f in p["forbidden"]:
                if f in figures(answer)["bd"]:
                    sentence = next((s for s in re.split(r"(?<=[.!?])\s+", answer.translate(_ARABIC_DIGITS))
                                     if f in _num_set_loose(s)), "")
                    if not _AS_OTHERS.search(sentence):  # quoted as another programme's is allowed
                        bad.append(("FORBIDDEN", f"{f} bd (another programme's figure)"))
            says_none = NOT_DOCUMENTED.search(answer) is not None
            if p["status"] == "not documented" and not says_none:
                bad.append(("NOT-SAID", "doesn't say the fees aren't documented"))
            if missing:
                bad.append(("MISSING", ", ".join(missing)))
            label = f"[{p['status']}] {p['name']} - run {run + 1}"
            # MENTIONED: correct answer that cites another programme's figure as
            # that programme's - reported in the findings, never a failure
            unknown = [(k, f) for k, f in bad if (p["name"], k) not in KNOWN_FINDINGS and k != "MENTIONED"]
            for k, f in bad:
                findings.append((p["name"], k, f, answer))
            if not bad:
                check(True, label)
            elif not unknown:
                print(f"  KNOWN {label}: " + "; ".join(f"{k} {f}" for k, f in bad))
                known_seen.append(label)
            else:
                check(False, label + ": " + "; ".join(f"{k} {f}" for k, f in unknown))
                print("        answer was:", " ".join(answer.split()))
    print("\nFindings (bucket 3 candidates):")
    if not findings:
        print("  none")
    for name in sorted({f[0] for f in findings}):
        kinds = sorted({f"{k} {f}" for n, k, f, _ in findings if n == name})
        note = "; ".join(v for (n, k), v in KNOWN_FINDINGS.items() if n == name)
        print(f"  {name}: {', '.join(kinds)}" + (f"  [known: {note}]" if note else ""))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    deterministic()
    if "--live" in sys.argv:
        live()
    print(f"\n{'All checks passed' if not failures else str(len(failures)) + ' check(s) FAILED'}"
          + (f" ({len(known_seen)} known findings shown as KNOWN)" if known_seen else ""))
    sys.exit(1 if failures else 0)
