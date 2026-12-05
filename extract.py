import os
import re
import sys
import json
import pdfplumber
from PIL import ImageOps
import subprocess
import tempfile

TESSERACT_PATH = r"C:\Users\University\AppData\Local\Tesseract-OCR\tesseract.exe"
PDF_DIR = "data/pdfs"
OUTPUT_DIR = "data/extracted"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Study-plan tables that are built from hundreds of tiny embedded images (one
# per word or cell - e.g. 314 images on one page of the Accounting study plan)
# instead of real text. Whole-page OCR drops entire rows of these tables
# (tested: it lost 3 of 5 rows in Accounting's Year 1 First Semester and most
# of Year 4) or reads them column by column (the Bachelor in Law plan, which
# separated every course from its prerequisite). Reading each cell on its own
# and rebuilding the rows by position recovers all of them. Maps filename ->
# set of 1-based page numbers, or None for every page.
CELL_OCR_PAGES = {
    "Bachelor-of-Accounting-3-5.pdf": None,
    "Bachelor-in-Law-AR-3-4.pdf": None,
    "LLB-Hons-Law-Study-Plan.pdf": None,  # replaced the old single LLB-Hons-Law-.pdf (its page 3)
    "Bachelor-of-Interior-Design-3-6.pdf": None,
    "Bachelor-of-Graphic-Design-3-6.pdf": None,
    "Bachelor-of-Political-Science-3-5.pdf": None,
    "BS-CS-cyber-security-track-Study-Plan.pdf": None,
    "BS-in-Computer-science-AI-track-Study-Plan.pdf": None,
    "Bachelor-of-Business-Administration-3-5.pdf": None,
    "Bachelor-in-Accounting-and-Finance02.pdf": None,
    "Bachelor-Computer-Science-Bridging-3-5.pdf": None,
    "BA-Hons-Business-Managment-Study-Plan.pdf": None,  # [sic] "Managment" - ASU's filename
}
# Pages whose text layer EXISTS but is missing visible text, so the "under 50
# characters -> OCR" fallback never fires: whole-page OCR replaces the text
# layer. The BA (Hons) Business Management brochure's text layer drops aims
# 1, 2, 4 and 5, half the programme summary and the "60% GPA" entry
# requirement (those lines are drawn as images). Same {filename: pages or
# None} shape as CELL_OCR_PAGES.
FULL_OCR_PAGES = {
    "BA-Hons-Business-Managment-Brochure.pdf": None,
    # text layer drops the first entry requirement (65% GPA / 60% Maths),
    # the "Foundation Year Completion Certificate" line and aims 4-5; OCR
    # reads both pages in full, programme name included
    "BEng-Hons-Architactural-Engineering-Brochure.pdf": None,
    # PhD in Business Administration brochure page 1: 249 "(cid:N)" tokens
    # standing in for real values ("Arabic", "12 Courses + Dissertation")
    "PHD-in-Business-Administration-Brochure.pdf": {1},
}
# The opposite case: a page over UNREADABLE_FONT_THRESHOLD only because of a
# small decorative strip, whose text layer is otherwise clean. OCR of the
# BEng (Hons) Civil Engineering brochure's page 1 lost the programme's own
# name ("BEng (Hons) cil sls aide Yee"); its text layer is correct apart from
# the badge strip at the bottom (109 "(cid:N)" tokens). The text layer is
# kept and only the lines holding "(cid:" are dropped.
TEXT_LAYER_PAGES = {
    "BEng-Hons-Civil-Engineering-Brochure.pdf": {1},
    "BEng-Hons-Mechanical-Engineering-Brochure.pdf": {1},  # same template, same badge strip
    "BEng-Hons-Electrical-and-Electronic-Engineering-Brochure.pdf": {1},
    "Civil-Engineering-Bridging01.pdf": {1},  # Civil Engineering (Bridging) brochure
    "Mechanical-Engineering-Bridging01.pdf": {1},  # Mechanical Engineering (Bridging) brochure
    "Architectural-Engineering-Bridging01.pdf": {1},  # Architectural Engineering (Bridging) brochure
    "Electrical-Electronic-Engineering-Bridging01.pdf": {1},  # Electrical (Bridging) brochure
    # PhD in Accounting brochure: whole-page OCR lost every white-on-blue
    # element (headings, coordinator / head-of-department names and emails);
    # the text layer keeps them but has "(cid:N)" tokens where the programme
    # values go - those are restored in SOURCE_TEXT_CORRECTIONS from the page
    "PhD-in-Accounting-Brochure.pdf": {1},
}
# Of the TEXT_LAYER_PAGES, those where "(cid:N)" tokens also sit at the start
# of a REAL line ("(cid:3)(cid:41)... Language of Study Mode of Study Dr.
# Rouya Hdeib" on the Architectural Bridging brochure): remove the tokens and
# drop only lines that are left as letter fragments ("K th in e Kg g id ...").
# Kept separate so the other brochures' existing chunks don't change.
TEXT_LAYER_STRIP_CID = {
    "Architectural-Engineering-Bridging01.pdf": {1},
}

def _strip_cid_line(line):
    """The line without "(cid:N)" tokens, or None if what's left is fragments
    (average word under 2.5 characters - the badge strip)."""
    text = re.sub(r"\(cid:\d+\)", "", line).strip()
    words = text.split()
    if not words or sum(len(w) for w in words) / len(words) < 2.5:
        return None
    return " ".join(words)
# Tested 300 vs 400: 400 fixed some Roman numerals but garbled semester headers
# ("Year 2 —- Second Semester", which retrieve.py then can't parse), course
# codes ("LAWO21") and the LLB's level column, so 300 it is - with single-line
# cells read in single-line mode, which gets the numerals right at 300 too.
CELL_OCR_RESOLUTION = 300
UNREADABLE_FONT_THRESHOLD = 20  # "(cid:N)" tokens on one page before it's OCR'd instead (see extract_pdf)
DASH_MAX_WIDTH = 13 # points: an image this narrow is a dash, not a word (see ocr_page_by_cells)
ROW_TOLERANCE = 5   # points: images outside a table whose vertical centres are this close are on the same line

# Errors in the SOURCE documents themselves (plus the odd extraction-layout
# problem a regex can't otherwise see past - each entry says which), corrected
# after extraction so the rest of the pipeline sees the right course code.
# filename -> [(wrong text, corrected text, why)]. Exact string replacement;
# main() warns if a listed correction no longer matches anything (e.g. ASU
# publishes a fixed PDF), so a stale entry can't fail silently.
SOURCE_TEXT_CORRECTIONS = {
    # BA (Hons) Business Management: OCR slips only (checked against the
    # rendered page), not source errors. The source's OWN quirks are left
    # alone: ASU_S_CSS listed twice (Semester 2 and Summer) and ASU_S_BCH
    # used for both Bahrain Civilisation and Arabic Language (0 credits).
    "BA-Hons-Business-Managment-Study-Plan.pdf": [
        ("ASU_S POS", "ASU_S_POS", "OCR lost the underscore"),
        ("ASU_S POA", "ASU_S_POA", "OCR lost the underscore"),
        ("ASU_4_ PDP.", "ASU_4_PDP", "OCR split the code and read a cell border as '.'"),
        ("Speakers - Ss", "Speakers 0 S", "the credits cell shows 0; OCR read '-'"),
        (" Ss ", " S ", "OCR read the level 'S' as 'Ss'"),
    ],
    "BA-Hons-Business-Managment-Brochure.pdf": [
        # white-on-blue section banners that OCR doesn't read; without them
        # nothing on the page says these are career paths / entry requirements
        ("1. Business Analyst", "Career Paths\n1. Business Analyst", "OCR dropped the 'Career Paths' banner"),
        ("Foundation Level / Year 1:", "Entry Requirements\nFoundation Level / Year 1:",
         "OCR dropped the 'Entry Requirements' banner"),
        ("HumanResourcesManager", "Human Resources Manager", "OCR ran the words together"),
        ("3 A-levels —- CCC", "3 A-levels - CCC", "OCR read the dash as '—-'"),
    ],
    # BEng (Hons) Civil Engineering (Bridging) module descriptors: OCR ran a
    # code into its title / read a stray underscore (checked on the page)
    "Civil-Engineering-Bridging-1-5-8.pdf": [
        ("ASU_5_HYDHydraulics", "ASU_5_HYD Hydraulics", "OCR dropped the space after the code"),
        ("ASU_6_CEM _Civil Engineering Materials", "ASU_6_CEM Civil Engineering Materials", "OCR read a stray '_'"),
    ],
    # BEng (Hons) Architectural Engineering (Bridging) descriptors: OCR ran
    # codes into titles (checked on the page)
    "Architectural-Engineering-Bridging03.pdf": [
        ("ASU_5_SD1Structural Design 1", "ASU_5_SD1 Structural Design 1", "OCR dropped the space after the code"),
        ("ASU_5_GT1Geotechnics1", "ASU_5_GT1 Geotechnics 1", "OCR dropped two spaces"),
        ("ASU_5_SD2Structural Design 2", "ASU_5_SD2 Structural Design 2", "OCR dropped the space after the code"),
        ("ASU_5 DA2Design Procedures", "ASU_5_DA2 Design Procedures", "OCR lost an underscore and a space"),
        ("ASU_6_FECForensic", "ASU_6_FEC Forensic", "OCR dropped the space after the code"),
        ("ASU_6_GT2Geotechnics2", "ASU_6_GT2 Geotechnics 2", "OCR dropped two spaces"),
        ("Structural Designand Analysis", "Structural Design and Analysis", "OCR ran two words together (2 headings)"),
    ],
    # PhD in Business Administration brochure page 1 (whole-page OCR)
    "PHD-in-Business-Administration-Brochure.pdf": [
        ("Dr. Ziad Putigat", "Dr. Ziad Zurigat", "OCR misread the name (the email says Ziad.Zurigat)"),
        ("mn in Business Arabic Full Time", "PhD in Business Administration Arabic Full Time",
         "OCR split the 'PhD in Business Administration' box across two lines"),
        # page 2 (text layer): same interleaved 3-column Career Paths list -
        # answers had "Administrative Affairs Expert & PR & Management" and
        # "Management Researcher", which the page doesn't say
        ("1. Chief Executive Officer 4. Expert in Private Sector 6. Assistant University Professor\nManagement\n"
         "2. Entrepreneur 7. Business Management Analyst\n5. Strategic Consultant in HRM,\n"
         "3. Expert in Public Sector 8. Administrative Affairs Expert &\nPR & Management\nManagement Researcher\n",
         "1. Chief Executive Officer\n2. Entrepreneur\n3. Expert in Public Sector Management\n"
         "4. Expert in Private Sector Management\n5. Strategic Consultant in HRM, PR & Management\n"
         "6. Assistant University Professor\n7. Business Management Analyst\n"
         "8. Administrative Affairs Expert & Researcher\n",
         "3-column list with wrapped items, interleaved in the text layer; rewritten as the page shows it"),
    ],
    # PhD in Accounting brochure page 1 (text layer, "(cid:N)" lines dropped):
    # the programme values were in the unreadable font - restored as the
    # rendered page shows them
    "PhD-in-Accounting-Brochure.pdf": [
        ("Final Qualification Language of Study Mode of Study Dr. Anwar Gasaymeh",
         "Final Qualification: PhD in Accounting | Language of Study: Arabic | Mode of Study: Full Time\n"
         "Head of Department: Dr. Anwar Gasaymeh",
         "programme values were '(cid:N)' tokens; restored from the rendered page"),
        ("Number of Courses\nStudy Period Total Credit Hours",
         "Study Period: 3 Years | Total Credit Hours: 54 Credit Hours | "
         "Number of Courses: 12 Courses + Dissertation (18 Credit Hours)",
         "programme structure values were '(cid:N)' tokens; restored from the rendered page"),
        ("Dr. Nadia Al-Shareeda", "Programme Coordinator: Dr. Nadia Al-Shareeda",
         "the white-on-blue label isn't in the text layer"),
        # page 2: the Career Paths list is 3 columns with wrapped items; the
        # text layer interleaves the columns' lines ("2. Tax Accounts Manager
        # Consultant", "Administrative & Financial 8. Financial Expert") and
        # one of 2 answers listed "Financial Expert" three times
        ("1. Expert in Managerial & 4. Financial Analyst 7. Assistant University Professor\nFinancial Accounting\n"
         "5. Administrative & Financial 8. Financial Expert\n2. Tax Accounts Manager Consultant\n"
         "3. Audit Manager 6. Risk & Investment Expert\n",
         "1. Expert in Managerial & Financial Accounting\n2. Tax Accounts Manager\n3. Audit Manager\n"
         "4. Financial Analyst\n5. Administrative & Financial Consultant\n6. Risk & Investment Expert\n"
         "7. Assistant University Professor\n8. Financial Expert\n",
         "3-column list with wrapped items, interleaved in the text layer; rewritten as the page shows it"),
    ],
    # PhD in Public Law brochure: a clean text layer (no "(cid:N)" tokens),
    # but the sidebar's contacts are interleaved with the programme boxes and
    # the box labels are separated from their values - rewritten in the same
    # "Label: value" form as the PhD in Accounting brochure, as the page shows
    "PhD-in-Public-Law-Brochure.pdf": [
        ("Dr. Amjad Al-Nagrash\nPhD in Public Law\n+973 16036127\namjad.alnagrash@asu.edu.bh\nProgramme Details\n"
         "Dr. Husein Bani Issa\nFinal Qualification Language of Study Mode of Study\n"
         "PhD in Public Law Arabic Full Time +973 16036122\nProgramme Structure\nhussain.baniessa@asu.edu.bh\n"
         "Study Period Total Credit Hours Number of Courses\n3 Years 54 Credit Hours 12 Courses+ Dissertation\n",
         "PhD in Public Law\n"
         "Programme Coordinator: Dr. Amjad Al-Nagrash | Office Number: +973 16036127 | Email: amjad.alnagrash@asu.edu.bh\n"
         "Head of Department: Dr. Husein Bani Issa | Office Number: +973 16036122 | Email: hussain.baniessa@asu.edu.bh\n"
         "Programme Details\n"
         "Final Qualification: PhD in Public Law | Language of Study: Arabic | Mode of Study: Full Time\n"
         "Programme Structure\n"
         "Study Period: 3 Years | Total Credit Hours: 54 Credit Hours | "
         "Number of Courses: 12 Courses + Dissertation (18 Credit Hours)\n",
         "sidebar contacts interleaved with the programme boxes; labels and values rejoined as the page shows them"),
        # the font's apostrophe / quotes come out as single guillemets
        ("‹Very Good›", "'Very Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, Master's, University's)"),
        # the accreditation badge strip: its curved captions come out as
        # letter soup
        ("3IN THE0 TOP 301+\nK th in e g g d lo o b m a o l a f c B c a r h e r d a i i t n a t a io c n hi f e r v o e m "
         "d R Q a S te R d a 5 ti n St g a S rs y i s n te t m he A R r a a n b R k e R a d e n g k 3 i i 0 n o t n g h s "
         "U i 2 n n 0 i t 2 v h e 6 e r s Q it S y Ra W n R k o a e r n d ld k 6 i U n 1 g n 3 s i i v n 2 e 0 t r h s 2 i "
         "6 e ty Q S t U R h a n e n i v T k e i e m r d s e i t 3 s y 0 H I 1 m i + g p h W a e c o r t r E l R d d a w "
         "u n c i k d a i t e n i o g in n s\nthe British Quality Assurance\nAgency for Higher Education\n(QAA)",
         "", "badge strip captions (curved text) extracted as letter fragments"),
        # page 2: 2-column Career Paths list with wrapped items, interleaved
        ("1. Judge Organisations\n2. Lawyer 6. Assistant University Professor\n"
         "3. Specialised International Arbitrator 7. Legal Advisor in Finance, Banking & Insurance\n"
         "4. Specialised Legal Consultant Sectors\n5. Legal Expert for Human Rights & International\n",
         "1. Judge\n2. Lawyer\n3. Specialised International Arbitrator\n4. Specialised Legal Consultant\n"
         "5. Legal Expert for Human Rights & International Organisations\n6. Assistant University Professor\n"
         "7. Legal Advisor in Finance, Banking & Insurance Sectors\n",
         "2-column list with wrapped items, interleaved in the text layer; rewritten as the page shows it"),
    ],
    # PhD in Private Law brochure: same template and same text-layer problems
    # as the PhD in Public Law's (the sidebar's layout differs slightly)
    "PhD-in-Private-Law-Brochure.pdf": [
        ("Dr. Nasiem Shawawreh\nPhD in Private Law\n+973 16036125\nnasiem.shawawreh@asu.edu.bh\nProgramme Details\n"
         "Final Qualification Language of Study Mode of Study Dr. Husein Bani Issa\n"
         "PhD in Private Law Arabic Full Time\n+973 16036122\nProgramme Structure\nhussain.baniessa@asu.edu.bh\n"
         "Study Period Total Credit Hours Number of Courses\n3 Years 54 Credit Hours 12 Courses+ Dissertation\n",
         "PhD in Private Law\n"
         "Programme Coordinator: Dr. Nasiem Shawawreh | Office Number: +973 16036125 | Email: nasiem.shawawreh@asu.edu.bh\n"
         "Head of Department: Dr. Husein Bani Issa | Office Number: +973 16036122 | Email: hussain.baniessa@asu.edu.bh\n"
         "Programme Details\n"
         "Final Qualification: PhD in Private Law | Language of Study: Arabic | Mode of Study: Full Time\n"
         "Programme Structure\n"
         "Study Period: 3 Years | Total Credit Hours: 54 Credit Hours | "
         "Number of Courses: 12 Courses + Dissertation (18 Credit Hours)\n",
         "sidebar contacts interleaved with the programme boxes; labels and values rejoined as the page shows them"),
        ("‹Very Good›", "'Very Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, Master's, University's, graduate's)"),
        ("3IN THE0 TOP 301+\nK th in e g g d l o o m ba o l a f c B c a r h e r d a i i t n a t a io ch n i f e r v o e m "
         "d R Q a S te R d a 5 ti n St g a S rs y i s n te t m he A R r a a n b R k e R a d e n g k 3 i i 0 n o t n g h s "
         "U i 2 n n 0 i t 2 v h e 6 e r s Q it S y Ra W n R k o a e r n d ld k 6 i U n 1 g n 3 s i i v n 2 e 0 t r h s 2 i "
         "6 e ty Q S t U R h a n e n i v T k e i e m r d s e i t 3 s y 0 H I 1 m i + g p h W a e c o r t r E l R d d a w "
         "u n c i k d a i t e n i o g in n s\nthe British Quality Assurance\nAgency for Higher Education\n(QAA)",
         "", "badge strip captions (curved text) extracted as letter fragments"),
        # page 2: 2-column Career Paths list with a wrapped item, interleaved.
        # Item 7 has no "Sectors" here (the Public Law brochure has it)
        ("1. Judge 5. Legal Expert for Human Rights & International\n2. Lawyer Organisations\n"
         "3. Specialised International Arbitrator 6. Assistant University Professor\n"
         "4. Specialised Legal Consultant 7. Legal Advisor in Finance, Banking & Insurance\n",
         "1. Judge\n2. Lawyer\n3. Specialised International Arbitrator\n4. Specialised Legal Consultant\n"
         "5. Legal Expert for Human Rights & International Organisations\n6. Assistant University Professor\n"
         "7. Legal Advisor in Finance, Banking & Insurance\n",
         "2-column list with a wrapped item, interleaved in the text layer; rewritten as the page shows it"),
    ],
    # Master in Computer Science brochure (added 2026-12-05; the plan and
    # descriptions were in the original corpus): same text-layer problems as
    # the PhD brochures. It has NO fee section.
    "Master-Computer-Science-1-2.pdf": [
        ("Programme Coordinator:\nDr. Ahmed Jedidi\nMaster in Computer Science\n+973 16036256\n"
         "Programme Details ahmed.jedidi@asu.edu.bh\nHead of Department:\n"
         "Final Qualification Language of Study Mode of Study Dr. Oualid Ali\nMaster Degree English Full Time\n"
         "+973 16036143\nProgramme Structure\noualid.ali@asu.edu.bh\n"
         "Study Period Total Credit Hours Number of Courses\n2 Years 36 Credit Hours 11 Courses\n",
         "Master in Computer Science\n"
         "Programme Coordinator: Dr. Ahmed Jedidi | Office Number: +973 16036256 | Email: ahmed.jedidi@asu.edu.bh\n"
         "Head of Department: Dr. Oualid Ali | Office Number: +973 16036143 | Email: oualid.ali@asu.edu.bh\n"
         "Programme Details\n"
         "Final Qualification: Master Degree | Language of Study: English | Mode of Study: Full Time\n"
         "Programme Structure\n"
         "Study Period: 2 Years | Total Credit Hours: 36 Credit Hours | Number of Courses: 11 Courses\n",
         "sidebar contacts interleaved with the programme boxes; labels and values rejoined as the page shows them"),
        ("3IN THE0 TOP 301+\na K thc in T eh Kg h ige id e n lvo o g fi eb md r a s g o t o ll m oa f u cb B n c oa a i r "
         "v fh le e rB ad a r ci a s i tc n i a h t r t y r e a i a o c d i i n n hn it i t f e a t r h ov to e i e om d n "
         "R Q a S te R d a 5 ti n St g a S rs y i s n te t m he A R r a a n b R k e R a d e n g k 3 i i 0 n o t n g h s "
         "U i 2 n n 0 i t 2 v h e 6 e r s Q it S y Ra W n R k o a e r n d ld k 6 i U n 1 g n 3 s i i v n 2 e 0 t r h s 2 i "
         "6 e ty Q S t U R h a n e n i v T k e i e m r d s e i t 3 s y 0 H I 1 m i + g p h W a e c o r t r E l R d d a w "
         "u n c i k d a i t e n i o g in n s\nthefr oBmrit itshhe Q Buraitliitsyh A Qssuuarlaitnyc e\n"
         "AAsgsuenracnyc feo rA Hgigehnecry Efdour cHaitgiohne r\nEduca(QtioAnA )(QAA)",
         "", "badge strip captions (curved text) extracted as letter fragments"),
        ("1. AI/ML Specialist 6. Blockchain Specialist\n2. Cybersecurity Manager 7. Systems Architect\n"
         "3. Data Scientist 8. IT Consultant\n4. Cloud Solutions Architect 9. Research Scientist in CS\n"
         "5. Software Development Manager 10. University Lecturer\n",
         "1. AI/ML Specialist\n2. Cybersecurity Manager\n3. Data Scientist\n4. Cloud Solutions Architect\n"
         "5. Software Development Manager\n6. Blockchain Specialist\n7. Systems Architect\n8. IT Consultant\n"
         "9. Research Scientist in CS\n10. University Lecturer\n",
         "2-column list read across the columns; rewritten in order as the page shows it"),
        ("University›s", "University's", "apostrophe extracted as a guillemet"),
    ],
    # Master in Computer Science study plan (original corpus, OCR'd): the
    # credit-hour / prerequisite cells of MCS625's row came out as "ee ee".
    # MCS625 is the one Master course with NO description anywhere, so this
    # row is its only source of a title - with the junk, asking "What does
    # Data Driven Decision Making cover?" didn't map to the code (answer: not
    # in the material) instead of "MCS625 - not described". Fixed as the
    # rendered page prints it (3 credit hours, prerequisite "-").
    "Master-Computer-Science-3-4.pdf": [
        ("MCS625 Data Driven Decision Making ee ee", "MCS625 Data Driven Decision Making 3 -",
         "OCR read the credit-hour and prerequisite cells as 'ee ee'"),
    ],
    # Master in Law brochure (added 2026-12-05; taught in Arabic, documents in
    # English): the sidebar is interleaved with the programme boxes, and a
    # "General Statistics" panel (three satisfaction rates) is interleaved
    # into the Aims list - both rewritten as the page shows them. It has NO
    # fee section.
    "Master-in-Law-Brochure.pdf": [
        ("Dr. Mohamed Abdel Salam\nMaster in Law\n+973 16036353\nmohamed.abdelsalam@asu.edu.bh\nProgramme Details\n"
         "Final Qualification Language of Study Mode of Study Dr. Amjad Al-Nagrash\nMaster in Law Arabic Full Time\n"
         "+973 16036127\nProgramme Structure\namjad.alnagrash@asu.edu.bh\nNumber of Courses\n"
         "Study Period Total Credit Hours\n9 Courses + Thesis or\n2 Years 36 Credit Hours\n10 Courses + Applied Project\n",
         "Master in Law\n"
         "Programme Coordinator: Dr. Mohamed Abdel Salam | Office Number: +973 16036353 | "
         "Email: mohamed.abdelsalam@asu.edu.bh\n"
         "Head of Department: Dr. Amjad Al-Nagrash | Office Number: +973 16036127 | Email: amjad.alnagrash@asu.edu.bh\n"
         "Programme Details\n"
         "Final Qualification: Master in Law | Language of Study: Arabic | Mode of Study: Full Time\n"
         "Programme Structure\n"
         "Study Period: 2 Years | Total Credit Hours: 36 Credit Hours | "
         "Number of Courses: 9 Courses + Thesis, or 10 Courses + Applied Project\n",
         "sidebar contacts interleaved with the programme boxes; labels and values rejoined as the page shows them"),
        ("Aims of the Programme General Statistics\nEmployer Satisfaction\n"
         "1. Meet the needs of society by providing graduates specialised in Public Law or Private Law,\nRate\n"
         "capable of serving it and working with high efficiency, by enabling students to acquire critical\n"
         "knowledge, use professional skills, and innovate in their application.\n90.00%\n"
         "2. Prepare graduates capable of using a combination of approaches to conduct critical analysis and\n"
         "evaluation in the field of existing and emerging legal issues.\n"
         "3. Encourage and foster rigorous scientific research and innovation among graduates in the legal\n"
         "Graduate Satisfaction\n"
         "field, and contribute to it, through developing their skills in using sound research methods, Rate\n"
         "methodology, ethics, and mastering its tools.\n"
         "4. Develop and refine graduates› scientific capabilities and create an appropriate climate for\n89.83%\n"
         "creativity and innovation in the legal field, in a manner consistent with professional ethics and\n"
         "social responsibility.\n"
         "5. Develop graduates› communication skills to convey complex information and ideas in the field Advisory Board\n"
         "of law, and work independently in this regard across changing contexts Satisfaction Rate\n"
         "3IN THE0 TOP 301+ 92.00%\n",
         "Aims of the Programme\n"
         "1. Meet the needs of society by providing graduates specialised in Public Law or Private Law, capable of "
         "serving it and working with high efficiency, by enabling students to acquire critical knowledge, use "
         "professional skills, and innovate in their application.\n"
         "2. Prepare graduates capable of using a combination of approaches to conduct critical analysis and "
         "evaluation in the field of existing and emerging legal issues.\n"
         "3. Encourage and foster rigorous scientific research and innovation among graduates in the legal field, "
         "and contribute to it, through developing their skills in using sound research methods, methodology, "
         "ethics, and mastering its tools.\n"
         "4. Develop and refine graduates' scientific capabilities and create an appropriate climate for "
         "creativity and innovation in the legal field, in a manner consistent with professional ethics and "
         "social responsibility.\n"
         "5. Develop graduates' communication skills to convey complex information and ideas in the field of law, "
         "and work independently in this regard across changing contexts.\n"
         "General Statistics: Employer Satisfaction Rate 90.00% | Graduate Satisfaction Rate 89.83% | "
         "Advisory Board Satisfaction Rate 92.00%\n",
         "a 'General Statistics' panel interleaved into the Aims list; separated as the page shows it"),
        ("K th in e g g d l o o m ba o l a f c B c a r h e r d a i i t n a t a io ch n i f e r v o e m "
         "d R Q a S te R d a 5 ti n St g a S rs y i s n te t m he A R r a a n b R k e R a d e n g k 3 i i 0 n o t n g h s "
         "U i 2 n n 0 i t 2 v h e 6 e r s Q it S y Ra W n R k o a e r n d ld k 6 i U n 1 g n 3 s i i v n 2 e 0 t r h s 2 i "
         "6 e ty Q S t U R h a n e n i v T k e i e m r d s e i t 3 s y 0 H I 1 m i + g p h W a e c o r t r E l R d d a w "
         "u n c i k d a i t e n i o g in n s\nthe British Quality Assurance\nAgency for Higher Education\n(QAA)",
         "", "badge strip captions (curved text) extracted as letter fragments"),
        ("1. Legal Researcher 5. Legal Consultant\n2. Judge 6. Specialist Legal Counsel\n"
         "3. International Arbitrator 7. University Lecturer\n4. Specialist Lawyer 8. Legal Affairs Manager\n",
         "1. Legal Researcher\n2. Judge\n3. International Arbitrator\n4. Specialist Lawyer\n5. Legal Consultant\n"
         "6. Specialist Legal Counsel\n7. University Lecturer\n8. Legal Affairs Manager\n",
         "2-column list read across the columns; rewritten in order as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, applicant's, University's)"),
    ],
    # Master in Business Administration (added 2026-12-05). Brochure page 2
    # (text layer): the 3-column Career Paths list with wrapped items is
    # interleaved; guillemet apostrophes / quotes.
    "Master-in-Business-Administration-Brochure.pdf": [
        ("1. Chief Executive Officer 5. Business Development 7. Innovation & Entrepreneurship\nManager Manager\n"
         "2. Strategy Manager\n6. International Marketing 8. University Lecturer\n3. Business Consultant\nManager\n"
         "4. Major Projects Manager\n",
         "1. Chief Executive Officer\n2. Strategy Manager\n3. Business Consultant\n4. Major Projects Manager\n"
         "5. Business Development Manager\n6. International Marketing Manager\n"
         "7. Innovation & Entrepreneurship Manager\n8. University Lecturer\n",
         "3-column list with wrapped items, interleaved in the text layer; rewritten as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (master's, Bachelor's, University's)"),
    ],
    # Master in Business Administration course descriptions (OCR'd)
    "Master-in-Business-Administration-Course-Descriptions.pdf": [
        ("ECQ601 - Managerial Economics", "ECO601 - Managerial Economics", "OCR read the O of ECO as Q"),
    ],
    # Master in Business Analytics (added 2026-12-05). Description headings
    # are "Title (CODE):" - the description parser reads a CODE at the start
    # of a line, so none of the 12 courses counted as described; rewritten
    # code-first. MBA607's heading prints "MABA607" (and "Application"
    # singular; the plan has "Applications") - the typo stays visible so a
    # search for it still lands here, and MABA607 is aliased to MBA607
    # (retrieve.CODE_ALIASES).
    "Master-in-Business-Analytics-Course-Descriptions.pdf": [
        ("Foundations for Business Analytics (MBA601):", "MBA601 Foundations for Business Analytics", "heading code-first"),
        ("Visualization for Business (MBA602):", "MBA602 Visualization for Business", "heading code-first"),
        ("Data Mining for Business (MBA603):", "MBA603 Data Mining for Business", "heading code-first"),
        ("Artificial Intelligence for Business (MBA604):", "MBA604 Artificial Intelligence for Business",
         "heading code-first"),
        ("Research Methods (MBA605):", "MBA605 Research Methods", "heading code-first"),
        ("Machine Learning (MBA606):", "MBA606 Machine Learning", "heading code-first"),
        ("Big Data Analytics and Application (MABA607):",
         "MBA607 Big Data Analytics and Applications\nNote: this heading prints the code as MABA607 and the "
         "title as 'Big Data Analytics and Application' - it is the study plan's MBA607.",
         "heading code-first; the source's MABA607 typo kept visible"),
        ("Decision Analytics (MBA608):", "MBA608 Decision Analytics", "heading code-first"),
        ("Consultancy Practice (MBA609):", "MBA609 Consultancy Practice", "heading code-first"),
        ("Special Topics in Business Analytics (MBA610):", "MBA610 Special Topics in Business Analytics",
         "heading code-first (twice - Option 1 and Option 2)"),
        ("Applied Project (MBA611):", "MBA611 Applied Project", "heading code-first"),
        ("Thesis (MBA612):", "MBA612 Thesis", "heading code-first"),
        ("(Al)", "(AI)", "OCR read AI as Al"),
        (" Al ", " AI ", "OCR read AI as Al"),
        (" Al,", " AI,", "OCR read AI as Al"),
    ],
    # Master in Business Analytics brochure page 2 (text layer): 2-column
    # Career Paths list read across the columns
    "Master-in-Business-Analytics-Brochure.pdf": [
        ("1. Data Analyst 7. Supply Chain Analyst\n2. Business Intelligence Analyst 8. Risk Analyst\n"
         "3. Data Scientist 9. Financial Analyst\n4. Business Analyst 10. Fraud Analyst\n"
         "5. Operations Analyst 11. Research Analyst\n6. Marketing Analyst 12. Consultant\n",
         "1. Data Analyst\n2. Business Intelligence Analyst\n3. Data Scientist\n4. Business Analyst\n"
         "5. Operations Analyst\n6. Marketing Analyst\n7. Supply Chain Analyst\n8. Risk Analyst\n"
         "9. Financial Analyst\n10. Fraud Analyst\n11. Research Analyst\n12. Consultant\n",
         "2-column list read across the columns; rewritten in order as the page shows it"),
    ],
    # Master in International Relations brochure (added 2026-12-05; text
    # layer): sidebar interleaved with the programme boxes, the badge strip's
    # captions run across columns, 2-column Career Paths with wrapped items.
    # It has NO fee section.
    "Master-in-International-Relations-Brochure.pdf": [
        ("Dr. Khaled AL Mhasneh\nMaster in International Relations\n+973 16036249\nProgramme Details\n"
         "Khaled.almhasneh@asu.edu.bh\nFinal Qualification Language of Study Mode of Study\nDr. Mahmoud Khalifa\n"
         "Master in\nArabic Full Time\nInternational Relations\n+973 16036262\nProgramme Structure\n"
         "mahmoud.khalifa@asu.edu.bh\nNumber of Courses\nStudy Period Total Credit Hours\n9 Courses + Thesis or\n"
         "2 Years 36 Credit Hours\n10 Courses + Applied Project\n",
         "Master in International Relations\n"
         "Programme Coordinator: Dr. Khaled AL Mhasneh | Office Number: +973 16036249 | "
         "Email: Khaled.almhasneh@asu.edu.bh\n"
         "Head of Department: Dr. Mahmoud Khalifa | Office Number: +973 16036262 | Email: mahmoud.khalifa@asu.edu.bh\n"
         "Programme Details\n"
         "Final Qualification: Master in International Relations | Language of Study: Arabic | Mode of Study: Full Time\n"
         "Programme Structure\n"
         "Study Period: 2 Years | Total Credit Hours: 36 Credit Hours | "
         "Number of Courses: 9 Courses + Thesis, or 10 Courses + Applied Project\n",
         "sidebar contacts interleaved with the programme boxes; labels and values rejoined as the page shows them"),
        ("3IN THE0 TOP 301+\nRated 5 Stars in the Ranked 30th in the QS Ranked 613 in the QS Ranked 301+ Worldwide in\n"
         "Kingdom of Bahrain achieved QS Rating System Arab Region University World University the Times Higher Education\n"
         "the global accreditation from Rankings 2026 Rankings 2026 University Impact Rankings\n"
         "the British Quality Assurance\nAgency for Higher Education\n(QAA)",
         "", "badge strip captions run across columns (as dropped from the other brochures)"),
        ("1. Diplomatic at the Ministry of Foreign Affairs (Third 5. Expert in international or geopolitical affairs\n"
         "Secretary, Second Secretary, First Secretary, Consul,\n6. Researcher or strategic analyst in research centres\n"
         "Chargé d’Affaires)\n7. Officer at the Shura Council or the Council of\n2. Government Sector Officer\n"
         "Representatives\n3. Officer in Regional and International Organizations\n"
         "8. Lecturer or researcher in Political Science and\n4. Political, strategic, or security advisor International Relations\n",
         "1. Diplomatic at the Ministry of Foreign Affairs (Third Secretary, Second Secretary, First Secretary, Consul, "
         "Chargé d’Affaires)\n2. Government Sector Officer\n3. Officer in Regional and International Organizations\n"
         "4. Political, strategic, or security advisor\n5. Expert in international or geopolitical affairs\n"
         "6. Researcher or strategic analyst in research centres\n7. Officer at the Shura Council or the Council of "
         "Representatives\n8. Lecturer or researcher in Political Science and International Relations\n",
         "2-column list with wrapped items, interleaved in the text layer; rewritten as the page shows it"),
    ],
    # Master in Commercial Law brochure page 2 (text layer): 2-column Career
    # Paths list; guillemet apostrophes / quotes
    "Master-in-Commercial-Law-Brochure.pdf": [
        ("1. Legal Advisor in Commercial Affairs 6. Commercial Law Researcher\n"
         "2. Lawyer for Companies & Financial Institutions 7. Corporate Legal Affairs Manager\n"
         "3. Commercial Arbitrator 8. Legal Expert in Financial Markets\n"
         "4. International Contracts Consultant 9. University Lecturer\n5. Expert in Maritime & Aviation Law\n",
         "1. Legal Advisor in Commercial Affairs\n2. Lawyer for Companies & Financial Institutions\n"
         "3. Commercial Arbitrator\n4. International Contracts Consultant\n5. Expert in Maritime & Aviation Law\n"
         "6. Commercial Law Researcher\n7. Corporate Legal Affairs Manager\n8. Legal Expert in Financial Markets\n"
         "9. University Lecturer\n",
         "2-column list read across the columns; rewritten in order as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, applicant's, University's)"),
    ],
    # Master of Accounting and Finance brochure page 2 (text layer): 3-column
    # Career Paths list; guillemet apostrophes / quotes
    "Master-of-Accounting-and-Finance-1-2.pdf": [
        ("1. Financial Analyst 4. Tax Manager 7. Stock Exchange Analyst\n"
         "2. Investment Consultant 5. Project Finance Consultant 8. University Lecturer\n"
         "3. Accounts Manager 6. Financial Risk Manager 9. Audit & Financial Control\n",
         "1. Financial Analyst\n2. Investment Consultant\n3. Accounts Manager\n4. Tax Manager\n"
         "5. Project Finance Consultant\n6. Financial Risk Manager\n7. Stock Exchange Analyst\n8. University Lecturer\n"
         "9. Audit & Financial Control\n",
         "3-column list read across the columns; rewritten in order as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, master's, University's)"),
    ],
    # Master in Political Science brochure page 2 (text layer): 3-column
    # Career Paths list (9 items - the live site shows a 10th, "Electoral
    # Campaign Manager", that is NOT in this PDF and is not added); guillemet
    # apostrophes / quotes
    "Master-of-Political-Science-1-2.pdf": [
        ("1. Political Consultant 4. Parliamentary Consultant 7. University Lecturer\n"
         "2. Public Policy Analyst 5. International Relations 8. Diplomat\nConsultant\n"
         "3. Strategic Researcher 9. News Analyst\n6. Security & Political Analyst\n",
         "1. Political Consultant\n2. Public Policy Analyst\n3. Strategic Researcher\n4. Parliamentary Consultant\n"
         "5. International Relations Consultant\n6. Security & Political Analyst\n7. University Lecturer\n"
         "8. Diplomat\n9. News Analyst\n",
         "3-column list with a wrapped item read across the columns; rewritten in order as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, master's, University's)"),
    ],
    # Master in Human Resources Management brochure page 2 (text layer):
    # 3-column Career Paths with wrapped items; guillemet apostrophes / quotes
    "Master-in-Human-Resources-Management-1-2.pdf": [
        ("1. Human Resources Manager 4. Labour Policy Consultant 7. Recruitment Manager\n"
         "2. Organisational Development 5. Training & Development 8. Performance & Competencies\n"
         "Consultant Manager Manager\n"
         "3. Workforce Planning Manager 6. Compensation & Benefits 9. University Lecturer\nManager\n",
         "1. Human Resources Manager\n2. Organisational Development Consultant\n3. Workforce Planning Manager\n"
         "4. Labour Policy Consultant\n5. Training & Development Manager\n6. Compensation & Benefits Manager\n"
         "7. Recruitment Manager\n8. Performance & Competencies Manager\n9. University Lecturer\n",
         "3-column list with wrapped items read across the columns; rewritten in order as the page shows it"),
        ("‹Good›", "'Good'", "quote marks extracted as guillemets"),
        ("›s", "'s", "apostrophe extracted as a guillemet (Bachelor's, master's, University's)"),
    ],
    # Student Handbook p.32, 4.4.2 Grade Classification: the last Bachelor row
    # is two overlapping text runs ("Below 50%" over "59% - 50%") that the text
    # layer interleaves; rewritten as the page shows it (2026-12-05
    # evaluation, Q5 - the grading-scale answer)
    "Student-Handbook_English-Corrected.pdf": [
        ("B5e9lo –w 5 500%% Fail F", "Below 50% Fail F",
         "two overlapping text runs interleaved by the text layer; rewritten as the page shows it"),
    ],
    # Master in Human Resources Management course descriptions: the one
    # heading written with an en dash (the glossary reads "CODE - Title")
    "Master-in-Human-Resources-Management-4-7.pdf": [
        ("HR638 – Motivations & Compensations Management", "HR638 - Motivations & Compensations Management",
         "heading written with an en dash; the other 15 use a hyphen"),
    ],
    # Master in Political Science course descriptions: one OCR slip
    "Master-of-Political-Science-4-7.pdf": [
        ("challenges posed by modemnity", "challenges posed by modernity", "OCR read 'rn' as 'mn'"),
    ],
    # PhD in Public Law course descriptions: PPL704 "Advanced Studies in Media
    # Legislation" is printed with the PhD in Business Administration's PBA733
    # Insurance and Risk Management description (condensed - insurance,
    # banking, takaful, risk management; nothing about media law). HELD BACK
    # pending Omar's decision on how the bot should answer about PPL704; until
    # then the course has its plan row (title, elective) but no description.
    "PhD-in-Public-Law-Course-Descriptions.pdf": [
        ("PPL 704 Advanced Studies in Media Legislation\n\nIntroduces insurance services and their marketing concept, "
         "compares capitalist and socialist\neconomic systems, covers the concept of social solidarity from an economic "
         "perspective, studies the\nbanking system, and covers the philosophy, objectives and types of insurance "
         "(commercial,\ncooperative, social, takaful, reinsurance), insurance management principles, risk management\n"
         "analysis and comparative strategies.\n\nPrerequisite: None\n\n",
         "", "HELD BACK: PPL704's printed description is PBA733 Insurance and Risk Management's (wrong subject)"),
    ],
    "BEng-Hons-Architactural-Engineering-Brochure.pdf": [
        ("1. Architectural Engineer", "Career Paths\n1. Architectural Engineer",
         "OCR dropped the 'Career Paths' banner"),
    ],
    "Bachelor-of-Business-Administration-6-15.pdf": [
        ("BABA465 - E-Business", "BA465 - E-Business",
         "typo in the course-description heading; the study plan lists BA465 E-Business. "
         "Uncorrected, the code parser read a course 'BABA 465', so BA 465's title and "
         "prerequisite were filed under the wrong code"),
    ],
    # Business Analytics track: code inconsistencies between its own study
    # plan and descriptions (found by Omar cross-checking the two). Only
    # corrected where the intended value is certain from the source itself.
    "Business-Analytics-Track-SP.pdf": [
        ("6 BA344 Database Systems MIS211", "6 MIS344 Database Systems MIS211",
         "BA344 is used twice in the plan (Database Systems in Year 3, Supply Chain Management in "
         "Year 4); the track's own description file calls Database Systems MIS 344. Uncorrected, "
         "the two courses merged: BA 344 got Database Systems' prerequisite (MIS 211)"),
        ("5 ST101 Principles of Statistics", "5 STA101 Principles of Statistics",
         "'ST101' here only; Principles of Statistics is STA101 everywhere else, incl. this plan's "
         "own BA241 prerequisite"),
    ],
    "Business-Analytics-Track-Description.pdf": [
        ("SAT 301 Business Statistics", "STA 301 Business Statistics",
         "heading typo; the study plan (and MIS 442's prerequisite) say STA301. Uncorrected, asking "
         "about STA 301 never retrieved this description"),
        ("databases in business analysis. Prerequisite MIS 344", "databases in business analysis. Prerequisite MIS 211",
         "MIS 344 listed as its own prerequisite (impossible); replaced with the study plan's value"),
        ("artificial intelligence. Prerequisite: MIS 467", "artificial intelligence. Prerequisite: MIS 442",
         "MIS 467 listed as its own prerequisite (impossible); replaced with the study plan's value"),
        ("Prerequisite: BA 496", "Prerequisite: BA 392",
         "BA 496 is the Human Resources track's capstone (Applied Research in HRM), not a "
         "Business Analytics course - a copy-paste mix-up between the two tracks' descriptions "
         "(spotted by Omar once the HR track was added; an earlier version of this note wrongly "
         "called BA 496 nonexistent). Replaced with this track's own study-plan value"),
        # NOT corrected - genuine disagreements, both plausible, left for ASU to
        # confirm: MIS 314 (plan BA251, description MIS 211) and MIS 345 (plan
        # BA231, description MIS 344).
    ],
    "Human-Resources-Track-SP.pdf": [
        ("5 ST101 Principles of Statistics", "5 STA101 Principles of Statistics",
         "same 'ST101' typo as the Business Analytics plan; STA101 everywhere else"),
        # NOT corrected: BA332's prerequisite cell is cut off in the PDF itself
        # ("BA102 +", last row of page 1). The general BA plan says "BA102 +
        # ENG102", but the missing part isn't stated here, so it isn't guessed;
        # retrieve.py skips a prerequisite ending in "+" as incomplete.
    ],
    "Bachelor-in-Accounting-and-Finance03.pdf": [
        ("Programme Compulsory Courses ACF102 - Principles of Accounting (II) E",
         "Programme Compulsory Courses\nACF102 - Principles of Accounting (II) E",
         "not a source error: OCR joined a section label and the ACF102 heading onto one line, so "
         "the heading wasn't at the start of a line and ACF102's description wasn't recognised as one"),
    ],
    "Human-Resources-Track-Description.pdf": [
        ("Prerequisite BA 90 + 361 Hrs", "Prerequisite BA361 + 90 Credit Hours",
         "garbled BA392 prerequisite (the code and the credit-hours figure interleaved); "
         "the study plan reads 'BA361 + 90 Credit Hours'"),
    ],
}

def apply_source_corrections(filename, pages_data):
    for wrong, right, why in SOURCE_TEXT_CORRECTIONS.get(filename, []):
        hits = sum(page["text"].count(wrong) for page in pages_data)
        if not hits:
            print(f"  WARNING: correction no longer matches in {filename}: {wrong!r} ({why})")
            continue
        for page in pages_data:
            page["text"] = page["text"].replace(wrong, right)
        print(f"  corrected {hits}x {wrong!r} -> {right!r}")
    return pages_data

# Study-plan tables that DO have a real text layer, but where plain
# extract_text() breaks rows apart: a cell that wraps onto two lines comes
# out as separate lines above and below the row ("BA101 + CS104+" /
# "4 MIS211 Management Information Systems 3 12 6" / "ENG102"), so the
# row parser saw an empty prerequisite column - a "confirmed no
# prerequisite" - for MIS211, BA361, BA392 and BA464 in the Business
# Analytics plan. Read cell by cell instead (text_page_by_cells).
CELL_TEXT_PAGES = {
    "Business-Analytics-Track-SP.pdf": None,
    "Human-Resources-Track-SP.pdf": None,
}

def text_page_by_cells(page):
    """Like ocr_page_by_cells, for a page with a real text layer: each table
    cell's own text (wrapped lines joined), rows written space-separated, and
    the lines outside the tables kept in position. dedupe_chars() removes the
    doubled letters some PDFs use to fake bold ("AASSUU" -> "ASU")."""
    page = page.dedupe_chars()
    tables = page.find_tables()
    items = []
    for table in tables:
        for row in table.rows:
            cells = []
            for box in row.cells:
                if box is None:
                    continue
                text = " ".join((page.crop(box).extract_text() or "").split())
                if text:
                    cells.append(_clean_cell(text))
            if cells:
                items.append((row.bbox[1], " ".join(cells)))
    def outside_tables(obj):
        return not any(t.bbox[0] <= obj["x0"] and obj["x1"] <= t.bbox[2] and t.bbox[1] <= obj["top"] and obj["bottom"] <= t.bbox[3]
                       for t in tables)
    for line in page.filter(outside_tables).extract_text_lines():
        items.append((line["top"], line["text"].strip()))
    items.sort(key=lambda item: item[0])
    lines = []
    for _, text in items:
        # a semester header spanning the table is found both as a table row
        # and as a line of text - keep one copy
        if text and (not lines or lines[-1] != text):
            lines.append(text)
    return "\n".join(lines)

# Pages replaced by a written-out transcription, because no automated
# extraction of them could be trusted: {filename: {page: transcription path}}.
# The university-wide fee table is ONE page of merged cells drawn as several
# overlapping table layers - plain text scrambled each programme's rows (the
# bot called the LLB's 5,760 BD per-year fee the full-degree total and mixed
# first-year and later-year tiers), per-cell OCR misread figures ("4860 BD" ->
# "AR60 BD"), and the ruling lines run through merged cells. The transcription
# (from the rendered page) writes each scholarship tier as one self-contained
# line; verify_transcription() checks it against the PDF's own text layer on
# every extraction.
#
# The BEng (Hons) Civil Engineering study plan (new curriculum) is a table
# drawn from 500 tiny images with no text layer: per-cell OCR returned
# garbage (the grid is 1,078 rectangles, no ruling lines) and whole-page OCR
# found at most 24 of the 29 module codes, misreading some (ASU_5_EHY as
# "ASU_S_EHY"). Transcribed row by row from the page rendered at 170 dpi.
TRANSCRIBED_PAGES = {
    "All-Programmes-Taught-in-English2.pdf": {1: "data/transcriptions/All-Programmes-Taught-in-English2.txt"},
    "BEng-Hons-Civil-Engineering-Study-Plan.pdf": {1: "data/transcriptions/BEng-Hons-Civil-Engineering-Study-Plan.txt"},
    # same kind of page (231 images, no text layer); the plan prints
    # "ASU_S_ ELA" with a stray space - transcribed as ASU_S_ELA
    "BEng-Hons-Mechanical-Engineering-Study-Plan.pdf": {1: "data/transcriptions/BEng-Hons-Mechanical-Engineering-Study-Plan.txt"},
    # and again: two full-page images, no text layer ("Architactural" [sic]
    # is ASU's filename; it also prints "ASU_S_ ELA")
    "BEng-Hons-Architactural-Engineering-Study-Plan.pdf": {1: "data/transcriptions/BEng-Hons-Architactural-Engineering-Study-Plan.txt"},
    "BEng-Hons-Electrical-and-Electronic-Engineering-Study-Plan.pdf": {
        1: "data/transcriptions/BEng-Hons-Electrical-and-Electronic-Engineering-Study-Plan.txt"},
    # BEng (Hons) Civil Engineering (Bridging): image-only plan over 2 pages;
    # a "Credit" column (10 / 20), not CATS, and no printed totals
    "Civil-Engineering-Bridging-3-4.pdf": {
        1: "data/transcriptions/Civil-Engineering-Bridging-3-4-p1.txt",
        2: "data/transcriptions/Civil-Engineering-Bridging-3-4-p2.txt"},
    # BEng (Hons) Mechanical Engineering (Bridging): same layout, 1 page
    "Mechanical-Engineering-Bridging-3.pdf": {1: "data/transcriptions/Mechanical-Engineering-Bridging-3.txt"},
    # BEng (Hons) Architectural Engineering (Bridging): same layout, 2 pages
    "Architectural-Engineering-Bridging02.pdf": {
        1: "data/transcriptions/Architectural-Engineering-Bridging02-p1.txt",
        2: "data/transcriptions/Architectural-Engineering-Bridging02-p2.txt"},
    # BEng (Hons) Electrical and Electronic Engineering (Bridging): 1 page
    "Electrical-Electronic-Engineering-Bridging02.pdf": {
        1: "data/transcriptions/Electrical-Electronic-Engineering-Bridging02.txt"},
    # PhD in Business Administration: image-only; page 1 is the year-by-year
    # schedule (its "Elective Course" rows have no code - slots filled from the
    # elective pool, written as such), page 2 the categorized tables
    # (Compulsory / Elective / Dissertation - the authoritative list)
    "PHD-in-Business-Administration-Study-Plan.pdf": {
        1: "data/transcriptions/PHD-in-Business-Administration-Study-Plan-p1.txt",
        2: "data/transcriptions/PHD-in-Business-Administration-Study-Plan-p2.txt"},
    # PhD in Accounting: same two-table layout (10-course elective pool)
    "PhD-in-Accounting-Study-Plan.pdf": {
        1: "data/transcriptions/PhD-in-Accounting-Study-Plan-p1.txt",
        2: "data/transcriptions/PhD-in-Accounting-Study-Plan-p2.txt"},
    # PhD in Public Law: image-only schedule (page 1) + elective table (page 2);
    # no separate compulsory table. Its ASU Credit / NQF Level columns are
    # printed swapped (10 / 3) - see the transcription's header
    "PhD-in-Public-Law-Study-Plan.pdf": {
        1: "data/transcriptions/PhD-in-Public-Law-Study-Plan-p1.txt",
        2: "data/transcriptions/PhD-in-Public-Law-Study-Plan-p2.txt"},
    # PhD in Private Law: same layout and the same swapped columns; prints
    # PRL702 as "702PRL" (twice)
    "PhD-in-Private-Law-Study-Plan.pdf": {
        1: "data/transcriptions/PhD-in-Private-Law-Study-Plan-p1.txt",
        2: "data/transcriptions/PhD-in-Private-Law-Study-Plan-p2.txt"},
    # Master in Business Administration (added 2026-12-05): the plan is one
    # image-only page of 240 tiny images - OCR read it column by column. The
    # brochure's page 1 has 205 "(cid:N)" tokens, and its OCR scrambled the
    # sidebar, the programme boxes and a "General Statistics" panel into the
    # text - transcribed from the rendered page instead. BA698 Thesis: the
    # plan's ASU Credit column prints 3, but 36 credit hours (27 + 9) and its
    # NQF credit 36 (x4, as on every other row) both give 9 - recorded as 9.
    "Master-in-Business-Administration-Study-Plan.pdf": {
        1: "data/transcriptions/Master-in-Business-Administration-Study-Plan-p1.txt"},
    "Master-in-Business-Administration-Brochure.pdf": {
        1: "data/transcriptions/Master-in-Business-Administration-Brochure-p1.txt"},
    # Master in Business Analytics (added 2026-12-05): the plan is one
    # image-only page (147 images); the brochure's page 1 text layer DROPS
    # lines (half the "Brief" paragraph, the ends of aims 1 and 4) -
    # transcribed from the rendered page. (The plan page has a 25-character
    # junk text layer - just over verify_transcription's 20-character "no
    # text layer" cut-off - so its check prints PROBLEMS; harmless.)
    "Master-in-Business-Analytics-Study-Plan.pdf": {
        1: "data/transcriptions/Master-in-Business-Analytics-Study-Plan-p1.txt"},
    "Master-in-Business-Analytics-Brochure.pdf": {
        1: "data/transcriptions/Master-in-Business-Analytics-Brochure-p1.txt"},
    # Master in International Relations (added 2026-12-05): one image-only
    # plan page (181 images)
    "Master-in-International-Relations-Study-Plan.pdf": {
        1: "data/transcriptions/Master-in-International-Relations-Study-Plan-p1.txt"},
    # Master in Commercial Law (added 2026-12-05): one image-only plan page
    # (no elective table - the pool comes from the course descriptions); the
    # brochure's page 1 has a 4-rate "General Statistics" panel interleaved
    # into the Aims - transcribed from the rendered page
    "Master-in-Commercial-Law-Study-Plan.pdf": {
        1: "data/transcriptions/Master-in-Commercial-Law-Study-Plan-p1.txt"},
    "Master-in-Commercial-Law-Brochure.pdf": {
        1: "data/transcriptions/Master-in-Commercial-Law-Brochure-p1.txt"},
    # Master of Accounting and Finance (added 2026-12-05): one image-only plan
    # page (225 images) - it DISAGREES with the programme's course
    # descriptions (BA602 / BA603 vs MAF691; MAF604 / MAF658 elective vs
    # compulsory), recorded in the transcription; brochure page 1 has a
    # 5-rate statistics panel interleaved into the Aims
    "Master-of-Accounting-and-Finance-3.pdf": {
        1: "data/transcriptions/Master-of-Accounting-and-Finance-3-p1.txt"},
    "Master-of-Accounting-and-Finance-1-2.pdf": {
        1: "data/transcriptions/Master-of-Accounting-and-Finance-1-2-p1.txt"},
    # Master in Political Science (added 2026-12-05): one image-only plan page
    # (167 images; ASU's ENG_Plan-Master-in-Political-Science.pdf export has
    # a text layer with the same content - used to check this transcription,
    # not ingested); brochure page 1's sidebar and 2-rate statistics panel
    # are interleaved into the programme boxes and Aims
    "Master-of-Political-Science-3.pdf": {
        1: "data/transcriptions/Master-of-Political-Science-3-p1.txt"},
    "Master-of-Political-Science-1-2.pdf": {
        1: "data/transcriptions/Master-of-Political-Science-1-2-p1.txt"},
    # Master in Human Resources Management (added 2026-12-05): one image-only
    # plan page (235 images); brochure page 1's sidebar and 5-rate
    # statistics panel are interleaved, and the CIPD affiliation is only a
    # logo (no text) - transcribed from the rendered page
    "Master-in-Human-Resources-Management-3.pdf": {
        1: "data/transcriptions/Master-in-Human-Resources-Management-3-p1.txt"},
    "Master-in-Human-Resources-Management-1-2.pdf": {
        1: "data/transcriptions/Master-in-Human-Resources-Management-1-2-p1.txt"},
}

def verify_study_plan_totals(transcription, label):
    """For a page with no text layer to compare against: each semester's
    module CATS must add up to the printed semester total, and each year's to
    the printed year total. Catches a dropped, duplicated or mis-typed row."""
    problems = []
    rows = re.findall(r"(?m)^Year (\d), (Semester \d|Summer): .* - (\d+) (?:CATS|credits)", transcription)
    totals = re.findall(
            r"(?m)^Year (\d) total: Semester 1 (\d+) CATS, Semester 2 (\d+) CATS, year (\d+) CATS", transcription)
    if not totals:
        # the Bridging plans print no totals, and the PhD plan's rows aren't in
        # this year/semester/CATS form - nothing to check against here;
        # transcribed and checked by eye (the PhD's 27 + 9 + 18 = 54 credit
        # hours is checked in check_phd_business_administration.py)
        print(f"  transcription check for {label}: no printed totals to check ({len(rows)} CATS/credit rows, "
              "checked by eye)")
        return
    for year, sem1, sem2, total in totals:
        for semester, printed in (("Semester 1", sem1), ("Semester 2", sem2)):
            got = sum(int(c) for y, s, c in rows if y == year and s == semester)
            if got != int(printed):
                problems.append(f"Year {year} {semester}: rows add up to {got}, table prints {printed}")
        if int(sem1) + int(sem2) != int(total):
            problems.append(f"Year {year}: {sem1} + {sem2} != {total}")
    print(f"  transcription check for {label} (no text layer - CATS totals): "
          + ("OK" if rows and not problems else "PROBLEMS"))
    for p in problems:
        print(f"    WARNING: {p}")

def verify_transcription(page, transcription, label):
    """Every BD amount and percentage must match the PDF's text layer in BOTH
    directions (nothing dropped, nothing invented), and every number in the
    transcription must occur somewhere in the PDF. Prints what's wrong."""
    pdf_text = page.dedupe_chars().extract_text() or ""
    # under 20 characters is no text layer (PhD plan page 2 has one stray "ر")
    if len(pdf_text.strip()) < 20:
        verify_study_plan_totals(transcription, label)
        return
    def amounts(t): return set(re.findall(r"(\d+(?:\.\d+)?)\s*BD", t))
    def percents(t): return set(re.findall(r"(\d+(?:\.\d+)?)\s*%", t))
    problems = []
    for name, fn in (("BD amounts", amounts), ("percentages", percents)):
        pdf_values, ours = fn(pdf_text), fn(transcription)
        if pdf_values - ours:
            problems.append(f"{name} in the PDF but not the transcription: {sorted(pdf_values - ours)}")
        if ours - pdf_values:
            problems.append(f"{name} in the transcription but not the PDF: {sorted(ours - pdf_values)}")
    unknown = set(re.findall(r"\d+(?:\.\d+)?", transcription)) - set(re.findall(r"\d+(?:\.\d+)?", pdf_text))
    if unknown:
        problems.append(f"numbers in the transcription that the PDF never prints: {sorted(unknown)}")
    print(f"  transcription check for {label}: " + ("OK" if not problems else "PROBLEMS"))
    for p in problems:
        print(f"    WARNING: {p}")

def extract_pdf(filepath):
    pages_data = []
    transcribed = TRANSCRIBED_PAGES.get(os.path.basename(filepath), {})
    cell_pages = CELL_OCR_PAGES.get(os.path.basename(filepath), False)
    text_cell_pages = CELL_TEXT_PAGES.get(os.path.basename(filepath), False)
    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages):
            if i + 1 in transcribed:
                with open(transcribed[i + 1], encoding="utf-8") as f:
                    text = f.read()
                verify_transcription(page, text, f"{os.path.basename(filepath)} page {i + 1}")
                pages_data.append({"page": i + 1, "text": text})
                continue
            if text_cell_pages is None or (text_cell_pages and i + 1 in text_cell_pages):
                text = text_page_by_cells(page)
                if text:
                    pages_data.append({"page": i + 1, "text": text})
                continue
            if cell_pages is None or (cell_pages and i + 1 in cell_pages):
                text = ocr_page_by_cells(page)
                if text:
                    pages_data.append({"page": i + 1, "text": text})
                continue
            full_ocr = FULL_OCR_PAGES.get(os.path.basename(filepath), False)
            if full_ocr is None or (full_ocr and i + 1 in full_ocr):
                text = ocr_page(page)
                if text:
                    pages_data.append({"page": i + 1, "text": text})
                continue
            text = page.extract_text()
            if i + 1 in TEXT_LAYER_STRIP_CID.get(os.path.basename(filepath), set()):
                lines = [_strip_cid_line(line) if "(cid:" in line else line for line in (text or "").splitlines()]
                pages_data.append({"page": i + 1, "text": "\n".join(l for l in lines if l is not None)})
                continue
            if i + 1 in TEXT_LAYER_PAGES.get(os.path.basename(filepath), set()):
                text = "\n".join(line for line in (text or "").splitlines() if "(cid:" not in line)
                pages_data.append({"page": i + 1, "text": text})
                continue
            if not text or len(text.strip()) < 50:
                ocr_text = ocr_page(page)
                if ocr_text and len(ocr_text.strip()) > len((text or "").strip()):
                    text = ocr_text
            elif text.count("(cid:") > UNREADABLE_FONT_THRESHOLD:
                # The page HAS a text layer, but in a font with no mapping
                # back to real characters, so words come out as "(cid:310)
                # (cid:309)..." - 36 to 767 such tokens per page against
                # ~300-400 words in the new LLB descriptors. OCR of the same
                # page reads cleanly, so it replaces the text layer.
                ocr_text = ocr_page(page)
                if ocr_text and ocr_text.count("(cid:") == 0:
                    text = ocr_text
            if text:
                pages_data.append({
                    "page": i + 1,
                    "text": text
                })
    return pages_data

def ocr_page(page):
    """Render a page as an image and run Tesseract OCR on it directly."""
    image = page.to_image(resolution=300).original
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "page.png")
        image.save(img_path)
        out_base = os.path.join(tmpdir, "page_ocr")
        subprocess.run([TESSERACT_PATH, img_path, out_base], check=True, capture_output=True)
        with open(out_base + ".txt", "r", encoding="utf-8") as f:
            return f.read()

def _ocr_image(image, psm):
    """OCR one cropped image. --psm 6 reads a block that may wrap over several
    lines (a table cell); --psm 7 reads exactly one line."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "cell.png")
        image.save(img_path)
        result = subprocess.run([TESSERACT_PATH, img_path, "stdout", "--psm", str(psm)], capture_output=True, check=True)
        return result.stdout.decode("utf-8", "replace").strip()

# Small, specific fixes for OCR misreads seen in these tables. Each one was
# observed in the actual output, not guessed.
_CELL_FIXES = [
    (re.compile(r"^(?:-{2,}|[—–])$"), "-"),               # "---" / "—" (no prerequisite) -> "-", the form retrieve.py's row parser expects
    (re.compile(r"\b([A-Z]{3})O(\d{3})\b"), r"\1\2"),      # "LAWO021" -> "LAW021"
    (re.compile(r"\$0C(\d{3})\b"), r"SOC\1"),              # "$0C101" -> "SOC101"
    (re.compile(r"\b(?:Il|ll|lI)\b"), "II"),               # "Accounting Il" -> "Accounting II"
    (re.compile(r"^(\d+)\.$"), r"\1"),                     # "3." -> "3"
    (re.compile(r"(\w) ?\|$"), r"\1 I"),                   # "Principles of Accounting |" -> "... I" (the Roman numeral, not a border)
    (re.compile(r"^\|$"), ""),                             # a cell that is nothing but a border line
]

def _clean_cell(text):
    for pattern, repl in _CELL_FIXES:
        text = pattern.sub(repl, text).strip()
    return text

def _overlaps(im, box):
    x0, top, x1, bottom = box
    return im["x0"] < x1 and im["x1"] > x0 and im["top"] < bottom and im["bottom"] > top

def ocr_page_by_cells(page):
    """OCR a table page built from many small embedded images, one table cell
    at a time.

    pdfplumber detects the table's own grid (its ruling lines are real vector
    lines even though the text is images), so each cell's exact box is known.
    Each cell is OCR'd on its own as a block, so a title or prerequisite that
    wraps onto a second line stays in its own row instead of becoming a
    separate line that breaks the row apart - which mattered: before this,
    ACC371's wrapped "ENG102+ACC102+CS104" prerequisite left its row looking
    like it had none, and retrieve.py recorded that as a confirmed "no
    prerequisite". Rows are written as space-separated cells, the same layout
    as the existing study-plan tables, so retrieve.py's row parsers read them.
    Images outside every table (page headings, section titles) are grouped
    into lines by position and read the same way."""
    rendered = page.to_image(resolution=CELL_OCR_RESOLUTION).original
    scale = CELL_OCR_RESOLUTION / 72

    def read(box, psm, images=()):
        x0, top, x1, bottom = box
        crop = rendered.crop((max(0, x0 * scale + 2), max(0, top * scale + 2), x1 * scale - 2, bottom * scale - 2))
        attempts = [crop, ImageOps.invert(ImageOps.grayscale(crop))]  # 2nd: white-on-blue header cells
        for image in attempts:
            lines = [_clean_cell(line) for line in _ocr_image(image, psm).splitlines()]
            text = _clean_cell(" ".join(line for line in lines if line))
            if text:
                return text
        # Tesseract reads nothing from a lone "-"/"---" (no prerequisite, no
        # course code for an elective slot). In these tables those dashes are
        # the only marks drawn as such narrow images (6-12 pt wide, vs 15+ pt
        # for any real word), so an unreadable cell holding only those is a dash.
        if images and all(im["width"] <= DASH_MAX_WIDTH for im in images):
            return "-"
        return ""

    items = []  # (top, text) - sorted by position at the end
    tables = page.find_tables()
    for table in tables:
        for row in table.rows:
            cells = []
            for box in row.cells:
                cell_images = [im for im in page.images if _overlaps(im, box)] if box else []
                if not cell_images:
                    continue  # spanned-over or empty cell: nothing to read
                text = read(box, 6, cell_images)
                # Block mode reliably reads a trailing "II" as just "I"
                # ("Intermediate Accounting II" -> "...I"); single-line mode
                # reads it correctly but garbles plenty of other cells (tested:
                # "University Elective (2)" -> "-", "Administrative Law 2" ->
                # "'Administrativelaw2 0"). So a cell ending in " I" is re-read
                # in single-line mode, and that result is used ONLY if it's the
                # same text ending in " II" instead.
                if text.endswith(" I"):
                    retry = read(box, 7, cell_images)
                    if retry == text + "I":
                        text = retry
                if text:
                    cells.append(text)
            if cells:
                items.append((row.bbox[1], " ".join(cells)))

    # Everything not inside a table: group by row, merge neighbouring words.
    outside = [im for im in page.images if not any(_overlaps(im, t.bbox) for t in tables)]
    rows = []
    for im in sorted(outside, key=lambda i: (i["top"], i["x0"])):
        mid = (im["top"] + im["bottom"]) / 2
        if rows and abs(rows[-1]["mid"] - mid) < ROW_TOLERANCE:
            rows[-1]["images"].append(im)
        else:
            rows.append({"mid": mid, "images": [im]})
    for row in rows:
        ims = row["images"]
        box = (min(i["x0"] for i in ims) - 2, min(i["top"] for i in ims) - 2, max(i["x1"] for i in ims) + 2, max(i["bottom"] for i in ims) + 2)
        text = read(box, 7)
        if text:
            items.append((box[1], text))

    items.sort(key=lambda item: item[0])
    return "\n".join(text for _, text in items)

# Sources with NO PDF at all: hand transcriptions of official material that
# only exists elsewhere (one page each). The PhD fee tables appear only on
# the Fees tab of each PhD's web page (screenshots) - none of the 12 PhD
# PDFs has a fee figure. Transcribed with every figure written out; the
# arithmetic was checked (400 x 54 = 21,600; 320 = 400 less 20%; 19,030 -
# 130 = 18,900; 315 = 350 less 10%; 18,760 - 130 = 18,630).
# {source name as cited: transcription file}
STANDALONE_TRANSCRIPTIONS = {
    "PhD-Programme-Fees-ASU-Website.txt": "data/transcriptions/PhD-Programme-Fees-ASU-Website.txt",
    # The two Business Administration tracks and the CS Bridging Programme
    # each have their own Fees tab (Omar's screenshots, 2026-12-05); the fee
    # table / Handbook / ADMIN-17 name only their parent programmes, so the
    # bot had been quoting the parent's figures as theirs. Checked: 92.7 x 15
    # = 1,390.5 per semester, x 2 = 2,781; 278.1 = 3 x 92.7 (236.39 / 194.7
    # are 278.1 less 15% / 30%, rounded as printed); 33 x 92.7 = 3,059.1;
    # 9 x 92.7 = 834.3.
    "Business-Analytics-Track-Fees-ASU-Website.txt": "data/transcriptions/Business-Analytics-Track-Fees-ASU-Website.txt",
    "Human-Resources-Track-Fees-ASU-Website.txt": "data/transcriptions/Human-Resources-Track-Fees-ASU-Website.txt",
    "Bachelor-Computer-Science-Bridging-Fees-ASU-Website.txt":
        "data/transcriptions/Bachelor-Computer-Science-Bridging-Fees-ASU-Website.txt",
    # Master in Computer Science's Fees tab (screenshot, 2026-12-05): 144.2 x 9
    # = 1,297.8 per semester, x 2 = 2,595.6 (= the fee table); adds the 250 BD
    # registration and the 20% / 10% scholarships the fee table calls "N/A"
    "Master-Computer-Science-Fees-ASU-Website.txt": "data/transcriptions/Master-Computer-Science-Fees-ASU-Website.txt",
    # Master in Law's Fees tab (screenshot, 2026-12-05): same tuition as the
    # Master in CS (144.2 x 9 = 1,297.8 per semester, x 2 = 2,595.6) but NO
    # scholarship section
    "Master-in-Law-Fees-ASU-Website.txt": "data/transcriptions/Master-in-Law-Fees-ASU-Website.txt",
    # the MBA's Fees tab (screenshot, 2026-12-05): identical to the Master in
    # Law's - same tuition, no scholarship section
    "Master-in-Business-Administration-Fees-ASU-Website.txt":
        "data/transcriptions/Master-in-Business-Administration-Fees-ASU-Website.txt",
    # the Master in Business Analytics' Fees tab (screenshot, 2026-12-05):
    # Master CS's structure (20% / 10% scholarships) plus extra notes; the
    # summer line is partly hidden in the screenshot
    "Master-in-Business-Analytics-Fees-ASU-Website.txt":
        "data/transcriptions/Master-in-Business-Analytics-Fees-ASU-Website.txt",
    # the Master in International Relations' Fees tab (screenshot,
    # 2026-12-05): Master CS's structure (20% / 10%); the screenshot is cut
    # off after "limited number of seats" - nothing below is transcribed
    "Master-in-International-Relations-Fees-ASU-Website.txt":
        "data/transcriptions/Master-in-International-Relations-Fees-ASU-Website.txt",
    # the Master in Commercial Law's Fees tab (screenshot, 2026-12-05): the
    # Master in Law's layout - no scholarship section
    "Master-in-Commercial-Law-Fees-ASU-Website.txt": "data/transcriptions/Master-in-Commercial-Law-Fees-ASU-Website.txt",
    # the Master in Human Resources Management's Fees tab (screenshot,
    # 2026-12-05): the Master in Law's layout - no scholarship section; the
    # summer line is visible
    "Master-in-Human-Resources-Management-Fees-ASU-Website.txt":
        "data/transcriptions/Master-in-Human-Resources-Management-Fees-ASU-Website.txt",
    # the Master of Accounting and Finance's Fees tab (screenshot,
    # 2026-12-05): Master CS's structure (20% / 10%); summer line cut off
    "Master-of-Accounting-and-Finance-Fees-ASU-Website.txt":
        "data/transcriptions/Master-of-Accounting-and-Finance-Fees-ASU-Website.txt",
    # the Master in Political Science's Fees tab (screenshot, 2026-12-05):
    # Master CS's structure (20% / 10%); summer line cut off
    "Master-of-Political-Science-Fees-ASU-Website.txt":
        "data/transcriptions/Master-of-Political-Science-Fees-ASU-Website.txt",
}


def extract_standalone(source):
    with open(STANDALONE_TRANSCRIPTIONS[source], encoding="utf-8") as f:
        text = f.read().strip()
    output_path = os.path.join(OUTPUT_DIR, os.path.splitext(source)[0] + ".json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"source": source, "pages": [{"page": 1, "text": text}]}, f, ensure_ascii=False, indent=2)
    print(f"  -> saved transcription {source} to {output_path}")


def main():
    # Optional filenames on the command line extract just those PDFs (or
    # standalone transcriptions), e.g.
    #   python extract.py Bachelor-of-Accounting-3-5.pdf
    # so adding a new document doesn't re-extract (and risk changing) the
    # existing ones.
    requested = sys.argv[1:]
    for source in STANDALONE_TRANSCRIPTIONS:
        if not requested or source in requested:
            extract_standalone(source)
    if requested and all(name in STANDALONE_TRANSCRIPTIONS for name in requested):
        return
    pdf_files = [f for f in requested if f not in STANDALONE_TRANSCRIPTIONS] or \
        [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDF files")

    for filename in pdf_files:
        filepath = os.path.join(PDF_DIR, filename)
        print(f"Extracting: {filename}")
        pages_data = apply_source_corrections(filename, extract_pdf(filepath))

        output_filename = filename.replace(".pdf", ".json")
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"source": filename, "pages": pages_data}, f, ensure_ascii=False, indent=2)

        print(f"  -> saved {len(pages_data)} pages to {output_path}")

if __name__ == "__main__":
    main()