"""
src/phase3/render.py
====================
Renders a generated paper as a PDF in the RVCE Part-B layout (Sl no | Question | M | BT | CO),
followed by an examiner-only annex with provenance and the governance checks.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepInFrame,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

EMBLEM = Path(__file__).resolve().parent / "assets" / "rvce_emblem.png"
INK = colors.HexColor("#141210")
RULE = colors.HexColor("#3a3631")
CREAM = colors.HexColor("#F3EDE1")

_base = ParagraphStyle("base", fontName="Times-Roman", fontSize=11, leading=14.5, textColor=INK)
_small = ParagraphStyle("small", parent=_base, fontSize=9, leading=12)
_center = ParagraphStyle("center", parent=_base, alignment=TA_CENTER)
_title = ParagraphStyle(
    "title", parent=_base, fontName="Times-Bold", fontSize=16, leading=20, alignment=TA_CENTER
)
_inst = ParagraphStyle("inst", parent=_base, fontName="Helvetica", fontSize=13.5, leading=17)
_addr = ParagraphStyle(
    "addr",
    parent=_base,
    fontName="Helvetica",
    fontSize=7.5,
    leading=9.5,
    textColor=colors.HexColor("#5b5750"),
)
_bold = ParagraphStyle("bold", parent=_base, fontName="Times-Bold")
_annex_h = ParagraphStyle(
    "annexh", parent=_base, fontName="Times-Bold", fontSize=12, spaceBefore=8, spaceAfter=4
)


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: s.rfind(" ", 0, n)].rstrip(",;:") + "…"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _letterhead(institution: str):
    """Emblem top-left with the college name and address beside it, as on RVCE papers."""
    text = [
        Paragraph(f'{institution}<super><font size="6">®</font></super>', _inst),
        Paragraph(
            "Mysore Road, RV Vidyaniketan Post,<br/>Bengaluru - 560059, Karnataka, India", _addr
        ),
    ]
    if not EMBLEM.exists():
        return Table([[text]], colWidths=[174 * mm])
    t = Table(
        [[Image(str(EMBLEM), width=22 * mm, height=21.6 * mm), text]],
        colWidths=[26 * mm, 148 * mm],
        hAlign="LEFT",
    )
    t.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return t


def _cie_front(paper: dict) -> list:
    h = paper["header"]
    story = [_letterhead(h["institution"]), Spacer(1, 10)]
    story += [
        Paragraph(h["department"], _title),
        Spacer(1, 6),
    ]
    head = Table(
        [
            [
                Paragraph(f"<b>Date:</b> {h['date']}", _base),
                Paragraph(f"<b>{h['test']}</b>", _center),
                Paragraph(f"<b>Max. Marks:</b> {h['max_marks']}", _base),
            ],
            [
                Paragraph(f"<b>Semester:</b> {h['semester']}", _base),
                Paragraph(f"<b>{h['program']}</b>", _center),
                Paragraph(f"<b>Duration:</b> {h['duration']}", _base),
            ],
            [
                Paragraph(f"<b>Course Title:</b> {_esc(h['course_title'])}", _base),
                "",
                Paragraph(f"<b>Course Code:</b> {h['course_code']}", _base),
            ],
        ],
        colWidths=[62 * mm, 62 * mm, 50 * mm],
    )
    head.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.8, INK),
                ("SPAN", (0, 2), (1, 2)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story += [head, Spacer(1, 12)]

    rows = [
        [
            Paragraph("<b>Sl no</b>", _base),
            Paragraph("<b>QUESTIONS – PART B</b>", _center),
            Paragraph("<b>M</b>", _center),
            Paragraph("<b>BT</b>", _center),
            Paragraph("<b>CO</b>", _center),
        ]
    ]
    for q in paper["questions"]:
        rows.append(
            [
                Paragraph(q["no"], _base),
                Paragraph(_esc(q["question"]), _base),
                Paragraph(str(q["marks"]), _center),
                Paragraph(str(q["bt"]), _center),
                Paragraph(q["co"][2:], _center),
            ]
        )
    t = Table(rows, colWidths=[13 * mm, 127 * mm, 11 * mm, 11 * mm, 12 * mm], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.8, INK),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story += [t, Spacer(1, 10)]
    story.append(
        Paragraph(
            "BT: Bloom's Taxonomy level (1 Remember · 2 Understand · 3 Apply · 4 Analyze · 5 Evaluate · 6 Create). "
            "CO: Course Outcome.",
            _small,
        )
    )

    return story


# ── SEE layouts ────────────────────────────────────────────────────────────────
_c = lambda size=10.5, bold=False, italic=False, align=TA_CENTER, lead=None: ParagraphStyle(  # noqa: E731
    f"s{size}{bold}{italic}{align}",
    parent=_base,
    fontName="Times-"
    + ("BoldItalic" if bold and italic else "Bold" if bold else "Italic" if italic else "Roman"),
    fontSize=size,
    leading=lead or size * 1.3,
    alignment=align,
)
LIGHT = colors.HexColor("#8a857c")


def _usn_boxes(width_mm: float = 62) -> Table:
    cell = width_mm / 10 * mm
    t = Table(
        [["USN"] + [""] * 10],
        colWidths=[12 * mm] + [cell] * 10,
        rowHeights=[7 * mm],
        hAlign="RIGHT",
    )
    t.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (0, 0), "Times-Bold", 10),
                ("BOX", (1, 0), (-1, 0), 0.8, INK),
                ("INNERGRID", (1, 0), (-1, 0), 0.6, INK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "RIGHT"),
            ]
        )
    )
    return t


def _mk(m: int) -> str:
    return f"{m:02d}"


def _cols(q: dict, columns: list[str]) -> list[str]:
    val = {"M": _mk(q["marks"]), "CO": q["co"][2:], "BT": str(q["bt"])}
    return [val[c] for c in columns]


def _see_front(paper: dict) -> list:
    h, qs, layout = paper["header"], paper["questions"], paper["layout"]
    cols = h["columns"]
    part_a = [q for q in qs if q.get("part") == "A"]
    by_main: dict[int, list[dict]] = {}
    for q in qs:
        if q.get("part") == "B":
            by_main.setdefault(q["main"], []).append(q)
    q_style = _c(10.5, align=0, lead=13.5)
    story: list = []

    if h["style"] == "2023":
        right = [
            Paragraph(f"<b>Question Paper ID: {h['paper_ref']}</b>", _c(11, align=2)),
            Spacer(1, 6),
            Paragraph(f"<b>Course Code: {h['course_code']}</b>", _c(11, align=2)),
            Spacer(1, 6),
            _usn_boxes(),
        ]
        top = Table([[_letterhead_small(h["institution"]), right]], colWidths=[80 * mm, 94 * mm])
        top.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        story += [
            top,
            Spacer(1, 4),
            Paragraph("<b>RV College of Engineering</b>", _c(12.5)),
            Spacer(1, 5),
            Paragraph("<b>(An Autonomous Institution Affiliated to VTU)</b>", _c(11)),
            Paragraph("R V Vidyanikethan Post", _c(10.5)),
            Paragraph("Mysuru Road Bengaluru - 560 059", _c(10.5)),
            Spacer(1, 10),
            Paragraph(f"<b>{_esc(h['exam_line'])}</b>", _c(11)),
            Spacer(1, 6),
            Paragraph(f"<b>{h['department'].upper()}</b>", _c(6.5)),
            Spacer(1, 4),
        ]
        mid = Table(
            [
                [
                    Paragraph(f"<b>Time : {h['time']}</b>", _c(10.5, align=0)),
                    Paragraph(f"<b>{_esc(h['course_title'])}</b>", _c(13)),
                    Paragraph(f"<b>Maximum Marks : {h['max_marks']}</b>", _c(10, align=2)),
                ]
            ],
            colWidths=[42 * mm, 90 * mm, 42 * mm],
        )
        mid.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        story += [
            mid,
            Paragraph("<b><i>Instructions to the students</i></b>", _c(10.5, align=0)),
            Spacer(1, 4),
        ]
        story += [
            Paragraph(f"{i}. {_esc(t)}", _c(10, align=0, lead=12.5))
            for i, t in enumerate(h["instructions"], 1)
        ]
        story += [Spacer(1, 10), Paragraph("<b>Part A</b>", _c(11.5)), Spacer(1, 6)]

        head = [
            Paragraph("<b>Question No</b>", _c(10.5)),
            Paragraph("<b>Question</b>", _c(10.5)),
        ] + [Paragraph(f"<b>{c}</b>", _c(10.5)) for c in cols]
        rows = [head] + [
            [Paragraph(q["no"], _c(10.5)), Paragraph(_esc(q["question"]), q_style)]
            + [Paragraph(v, _c(10.5)) for v in _cols(q, cols)]
            for q in part_a
        ]
        ta = Table(rows, colWidths=[20 * mm, 124 * mm, 10 * mm, 10 * mm, 10 * mm], repeatRows=1)
        ta.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, LIGHT),
                    ("LINEAFTER", (0, 0), (-2, -1), 0.4, LIGHT),
                    ("BOX", (0, 0), (-1, -1), 0.4, LIGHT),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story += [ta, PageBreak(), Paragraph("<b>Part B</b>", _c(11.5)), Spacer(1, 6)]

        rows = [
            [Paragraph("<b>Question No</b>", _c(10.5)), Paragraph("<b>Question</b>", _c(10.5))]
            + [Paragraph(f"<b>{c}</b>", _c(10.5)) for c in cols]
        ]
        styles = [
            ("LINEAFTER", (0, 0), (-2, -1), 0.4, LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.4, LIGHT),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
        or_after = {a for a, _ in layout["or_pairs"]}
        for main in layout["part_b"]:
            for q in by_main.get(main["no"], []):
                rows.append(
                    [Paragraph(q["no"], _c(10.5)), Paragraph(_esc(q["question"]), q_style)]
                    + [Paragraph(v, _c(10.5)) for v in _cols(q, cols)]
                )
            styles.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 1.1, INK))
            if main["no"] in or_after:
                rows.append(["", Paragraph("<b>OR</b>", _c(10.5)), "", "", ""])
                styles.append(("LINEBELOW", (0, len(rows) - 1), (-1, len(rows) - 1), 1.1, INK))
        tb = Table(rows, colWidths=[20 * mm, 124 * mm, 10 * mm, 10 * mm, 10 * mm], repeatRows=1)
        tb.setStyle(TableStyle(styles))
        story.append(tb)
    else:  # 2022 batch layout
        right = [
            Paragraph(f"<b>{h['course_code']}</b>", _c(11, align=2)),
            Spacer(1, 6),
            _usn_boxes(58),
        ]
        top = Table(
            [[_emblem(16), right]] if EMBLEM.exists() else [["", right]],
            colWidths=[40 * mm, 134 * mm],
        )
        top.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        story += [
            top,
            Spacer(1, 2),
            Paragraph(
                '<b>RV COLLEGE OF ENGINEERING<super><font size="7">®</font></super></b>', _c(14)
            ),
            Paragraph("<b>(An Autonomous Institution affiliated to VTU)</b>", _c(11.5)),
            Paragraph(f"<b>{_esc(h['exam_line'])}</b>", _c(11.5)),
            Paragraph(f"<b>{h['department']}</b>", _c(11)),
            Paragraph(f"<b>{h['course_title'].upper()}</b>", _c(12.5)),
            Spacer(1, 2),
        ]
        tm = Table(
            [
                [
                    Paragraph(f"<b><i>Time: {h['time']}</i></b>", _c(11, align=0)),
                    Paragraph(f"<b><i>Maximum Marks: {h['max_marks']}</i></b>", _c(11, align=2)),
                ]
            ],
            colWidths=[87 * mm, 87 * mm],
        )
        tm.setStyle(
            TableStyle(
                [("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]
            )
        )
        story += [tm, Paragraph("<b><i>Instructions to candidates:</i></b>", _c(11, align=0))]
        story += [
            Paragraph(
                f"{i}. {_esc(t)}",
                ParagraphStyle(
                    f"ins{i}", parent=_c(11, align=4, lead=14), leftIndent=16, firstLineIndent=-10
                ),
            )
            for i, t in enumerate(h["instructions"], 1)
        ]
        story.append(Spacer(1, 10))

        hdr = Table(
            [[Paragraph("<b>PART-A</b>", _c(11.5))] + [Paragraph(c, _c(11)) for c in cols]],
            colWidths=[144 * mm, 10 * mm, 10 * mm, 10 * mm],
        )
        story += [hdr]
        rows = []
        for i, q in enumerate(part_a):
            rows.append(
                [
                    Paragraph("1" if i == 0 else "", _c(11)),
                    Paragraph(q["no"], _c(11)),
                    Paragraph(_esc(q["question"]), _c(11, align=4, lead=14)),
                ]
                + [Paragraph(v, _c(11)) for v in _cols(q, cols)]
            )
        ta = Table(rows, colWidths=[10 * mm, 14 * mm, 120 * mm, 10 * mm, 10 * mm, 10 * mm])
        ta.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.8, INK),
                    ("LINEAFTER", (2, 0), (-2, -1), 0.8, INK),
                    ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                    ("VALIGN", (0, 0), (1, -1), "TOP"),
                ]
            )
        )
        story += [ta, Spacer(1, 14), Paragraph("<b>PART-B</b>", _c(11.5)), Spacer(1, 6)]

        rows, styles = [], [
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("VALIGN", (0, 0), (1, -1), "TOP"),
        ]
        or_after = {a for a, _ in layout["or_pairs"]}
        for main in layout["part_b"]:
            first = len(rows)
            for j, q in enumerate(by_main.get(main["no"], [])):
                rows.append(
                    [
                        Paragraph(str(main["no"]) if j == 0 else "", _c(11)),
                        Paragraph(q["no"][-1], _c(11)),
                        Paragraph(_esc(q["question"]), _c(11, align=4, lead=14)),
                    ]
                    + [Paragraph(v, _c(11)) for v in _cols(q, cols)]
                )
            if main["no"] in or_after:
                rows.append(["", "", Paragraph("<b>OR</b>", _c(11)), "", "", ""])
            last = len(rows) - 1
            styles += [
                ("BOX", (0, first), (-1, last), 0.8, INK),
                ("LINEAFTER", (2, first), (-2, last), 0.8, INK),
            ]
        tb = Table(rows, colWidths=[10 * mm, 10 * mm, 124 * mm, 10 * mm, 10 * mm, 10 * mm])
        tb.setStyle(TableStyle(styles))
        story.append(tb)

    story += [
        Spacer(1, 10),
        Paragraph(
            "BT: Bloom's Taxonomy level (1 Remember · 2 Understand · 3 Apply · 4 Analyze · 5 Evaluate · 6 Create). CO: Course Outcome.",
            _small,
        ),
    ]
    return story


def _emblem(size_mm: float):
    return Image(str(EMBLEM), width=size_mm * mm, height=size_mm * 0.98 * mm, hAlign="LEFT")


def _letterhead_small(institution: str):
    text = [
        Paragraph(
            f'{institution}<super><font size="5">®</font></super>',
            ParagraphStyle("ls", parent=_inst, fontSize=10, leading=12),
        ),
        Paragraph(
            "Mysore Road, RV Vidyaniketan Post,<br/>Bengaluru - 560059, Karnataka, India",
            ParagraphStyle("la", parent=_addr, fontSize=6, leading=7.5),
        ),
    ]
    if not EMBLEM.exists():
        return text
    t = Table(
        [[Image(str(EMBLEM), width=15 * mm, height=14.7 * mm), text]],
        colWidths=[18 * mm, 62 * mm],
        hAlign="LEFT",
    )
    t.setStyle(
        TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])
    )
    return t


def paper_pdf(paper: dict, checks: list[dict] | None = None) -> bytes:
    buf = BytesIO()
    h = paper["header"]
    status = paper["status"].upper()

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Italic", 8)
        canvas.setFillColor(RULE)
        canvas.drawString(
            18 * mm,
            10 * mm,
            f"QuestionCraft · {paper['paper_id']} · {status}"
            + (
                ""
                if status == "APPROVED"
                else " · not for release until approved by the course coordinator"
            ),
        )
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"{h['course_code']} {h.get('test') or 'SEE'}",
        author="QuestionCraft",
    )
    if paper.get("format", "cie").startswith("see"):
        story = _see_front(paper)
    else:
        # A CIE paper is a single page, like the RVCE original: shrink to fit when the
        # questions run long instead of pushing Q5 onto a second page.
        story = [
            KeepInFrame(174 * mm, 258 * mm, _cie_front(paper), mode="shrink"),
        ]

    # Examiner annex
    story += [PageBreak(), Paragraph("Examiner annex: provenance and checks", _title), Spacer(1, 6)]
    p, a = paper["provenance"], paper["analytics"]
    meta = [
        ["Paper ID", paper["paper_id"]],
        ["Status", status],
        ["Generated", p["generated_at"]],
        ["Model", f"{p['model']} v{p['model_version']}"],
        ["Seed / blueprint hash", f"{p['seed']} / {p['blueprint_hash'][:12]}"],
        [
            "Candidates considered",
            f"{a['candidates_considered']} ({a['rejected_as_too_similar']} rejected as too close to a past question)",
        ],
        ["Marks by BT", ", ".join(f"{k}: {v}" for k, v in a["marks_by_bt"].items())],
        ["Marks by CO", ", ".join(f"{k}: {v}" for k, v in a["marks_by_co"].items())],
    ]
    mt = Table(
        [[Paragraph(f"<b>{k}</b>", _small), Paragraph(_esc(v), _small)] for k, v in meta],
        colWidths=[48 * mm, 126 * mm],
    )
    mt.setStyle(
        TableStyle(
            [("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        )
    )
    story += [mt, Paragraph("Per-question evidence", _annex_h)]

    ev = [
        [
            Paragraph(f"<b>{x}</b>", _small)
            for x in ("Q", "Closest past question", "Sim.", "Model BT")
        ]
    ]
    for q in paper["questions"]:
        mc = q.get("model_check") or {}
        ev.append(
            [
                Paragraph(q["no"], _small),
                Paragraph(
                    _esc(
                        f"{_clip(q['novelty']['closest_past_question'], 160)} ({q['novelty']['closest_past_exam']})"
                    ),
                    _small,
                ),
                Paragraph(f"{q['novelty']['max_similarity']:.2f}", _small),
                Paragraph(
                    f"{mc.get('predicted_bt', '–')} vs {q['bt']}"
                    + ("" if mc.get("agrees", True) else " · review"),
                    _small,
                ),
            ]
        )
    et = Table(ev, colWidths=[10 * mm, 126 * mm, 14 * mm, 24 * mm], repeatRows=1)
    et.setStyle(
        TableStyle(
            [("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        )
    )
    story.append(et)

    if checks:
        story.append(Paragraph("Governance checks", _annex_h))
        ct = Table(
            [
                [
                    Paragraph(
                        "PASS" if c["passed"] else ("FAIL" if c["blocking"] else "REVIEW"), _small
                    ),
                    Paragraph(f"<b>{_esc(c['check'])}</b>", _small),
                    Paragraph(_esc(c["evidence"]), _small),
                ]
                for c in checks
            ],
            colWidths=[16 * mm, 58 * mm, 100 * mm],
        )
        ct.setStyle(
            TableStyle(
                [("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP")]
            )
        )
        story.append(ct)

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return buf.getvalue()
