"""
Build the journal-ready .docx of Article 2 from the two markdown manuscripts
===========================================================================
Assembles ``docs/article2_v2_ru.docx`` from ``docs/article2_v2_ru.md`` (Russian
part) and ``docs/article2_v2_en.md`` (English metadata block), reusing the
submission file ``docs/new_paper_Ozerov_etc_3_new.docx`` as the package
template: styles, numbering, settings, font table and theme are transplanted
verbatim, so the result keeps the journal's fonts and page geometry.

Every formula of the manuscript is the OMML object of the submission file,
moved to the place the markdown gives it: equations (1)--(5) are transplanted
unchanged and the fusion definition keeps the OMML of the old equation (8),
renumbered to (6) because the rewritten text refers to it as the sixth
formula.  Nothing is retyped, so the symbols cannot drift from the original.

The build is deterministic: parts are written with a fixed timestamp and in a
fixed order, so two runs on the same inputs give byte-identical files.

Usage
-----
    python experiments/build_article2_docx.py
    python experiments/build_article2_docx.py --out /tmp/a2.docx --audit
"""

import argparse
import os
import re
import struct
import sys
import zipfile
from xml.sax.saxutils import escape

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(REPO_ROOT, "docs", "new_paper_Ozerov_etc_3_new.docx")
RU_MD = os.path.join(REPO_ROOT, "docs", "article2_v2_ru.md")
EN_MD = os.path.join(REPO_ROOT, "docs", "article2_v2_en.md")
DEFAULT_OUT = os.path.join(REPO_ROOT, "docs", "article2_v2_ru.docx")

TEXT_WIDTH = 9070          # twips between the margins of the template
FIGURE_WIDTH = 5759450     # EMU, the width the submission file used
MATH = '<w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
MONO = '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New"/>'
BODY_PPR = ('<w:spacing w:line="360" w:lineRule="auto"/>'
            '<w:ind w:firstLine="709"/><w:jc w:val="both"/>')
BANNED = ("поданной версии", "revision_notes", "pilot_notes", "Это рукопись",
          "переработ", "Pilot 4", "Pilot 5", "version 1.0", "версии 1.0")

TEXT = re.compile(r"<w:t(?: [^>]*)?>(.*?)</w:t>", re.S)
MATHTEXT = re.compile(r"<m:t(?: [^>]*)?>(.*?)</m:t>", re.S)
NUMBERED = re.compile(r"^[,\s]*\((\d+)\)$")
IMAGE = re.compile(r"^!\[(.+)\]\((.+)\)$")
EQUATION = re.compile(r"^\s+`(.+?)`[,.]?\s+\((\d+)\)\s*$")
LIST_ITEM = re.compile(r"^(\d+)\.\s+(.*)$")
CAPTION = re.compile(r"^\*\*Таблица\s+([0-9]+[абвa-c]?)\.\*\*\s*(.*)$")
INLINE = re.compile(r"\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`")


def read_package(path: str) -> dict:
    """All parts of a docx package as ``{part name: bytes}``."""
    with zipfile.ZipFile(path) as package:
        return {name: package.read(name) for name in package.namelist()}


def split_document(document: bytes) -> tuple:
    """Return ``(head, body, sect_pr)`` of ``word/document.xml``."""
    text = document.decode("utf-8")
    cut = text.index("<w:body>") + len("<w:body>")
    return text[:cut], text[cut:], text[text.rindex("<w:sectPr"):]


def source_equations(body: str) -> dict:
    """``{number: oMath xml}`` for every numbered display equation."""
    found = {}
    for paragraph in re.findall(r"<w:p\b.*?</w:p>", body, re.S):
        if "<m:oMath" not in paragraph:
            continue
        text = "".join(TEXT.findall(paragraph)).strip()
        match = NUMBERED.match(text)
        if not match:
            continue
        found[int(match.group(1))] = "".join(
            re.findall(r"<m:oMath>.*?</m:oMath>", paragraph, re.S))
    return found


def png_size(path: str) -> tuple:
    """``(width, height)`` in pixels, read from the IHDR chunk."""
    with open(path, "rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise SystemExit(f"not a PNG file: {path}")
    return struct.unpack(">II", header[16:24])


def code_span(text: str) -> bool:
    """True for spans that are file names or shell commands, not variables."""
    return ("/" in text or text.endswith(".py") or text.startswith("python")
            or text.startswith("--"))


def tokenize(text: str, bold=False, italic=False) -> list:
    """Inline markdown of one paragraph as ``(text, bold, italic, code)``."""
    tokens, position = [], 0
    for match in INLINE.finditer(text):
        if match.start() > position:
            tokens.append((text[position:match.start()], bold, italic, False))
        if match.group(1) is not None:
            tokens += [(t, True, i, c) for t, _b, i, c in
                       tokenize(match.group(1))]
        elif match.group(2) is not None:
            tokens += [(t, b, True, c) for t, b, _i, c in
                       tokenize(match.group(2))]
        else:
            tokens.append((match.group(3), bold, italic, True))
        position = match.end()
    if position < len(text):
        tokens.append((text[position:], bold, italic, False))
    return tokens


def runs(text: str, size=None, bold=False, italic=False) -> str:
    """Run XML for one piece of inline markdown."""
    out = []
    for chunk, is_bold, is_italic, is_code in tokenize(text):
        if not chunk:
            continue
        span = is_code and code_span(chunk)
        fonts = (MONO if span else MATH) if is_code else ""
        weight = "<w:b/>" if (bold or is_bold) else ""
        if is_code:
            slant = "" if span else "<w:i/>"
        else:
            slant = "<w:i/>" if (italic or is_italic) else ""
        metrics = ('<w:sz w:val="%d"/><w:szCs w:val="%d"/>' % (size, size)
                   if size else "")
        props = fonts + weight + slant + metrics
        rpr = "<w:rPr>%s</w:rPr>" % props if props else ""
        out.append('<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>'
                   % (rpr, escape(chunk)))
    return "".join(out)


def starts_block(line: str) -> bool:
    """True for lines that begin a block of their own, not a continuation."""
    stripped = line.lstrip()
    return (stripped.startswith(("#", "|", "```", "![", "¹", "²"))
            or bool(re.match(r"^\s{2,}`", line))
            or bool(LIST_ITEM.match(stripped)))


def parse_table(lines: list) -> tuple:
    """``(header, rows)`` of a markdown table, separator line dropped."""
    cells = [[cell.strip() for cell in line.strip().strip("|").split("|")]
             for line in lines]
    body = []
    for row in cells[1:]:
        if all(cell and set(cell) <= set("-:") for cell in row):
            continue
        body.append(row)
    return cells[0], body


def parse(text: str) -> list:
    """Split a markdown manuscript into ``(kind, payload)`` blocks."""
    lines, blocks, index = text.splitlines(), [], 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("```"):
            code, index = [], index + 1
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            blocks.append(("code", code))
            index += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("h%d" % level, line[level:].strip()))
            index += 1
        elif line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(lines[index])
                index += 1
            blocks.append(("table", parse_table(rows)))
        elif IMAGE.match(line.strip()):
            match = IMAGE.match(line.strip())
            blocks.append(("image", match.group(1), match.group(2)))
            index += 1
        elif EQUATION.match(line):
            match = EQUATION.match(line)
            blocks.append(("equation", int(match.group(2)), match.group(1)))
            index += 1
        elif LIST_ITEM.match(line):
            items = []
            while index < len(lines):
                match = LIST_ITEM.match(lines[index])
                if match:
                    items.append([match.group(2)])
                    index += 1
                elif items and re.match(r"^\s{2,}\S", lines[index]):
                    items[-1].append(lines[index].strip())
                    index += 1
                else:
                    break
            blocks.append(("list", [" ".join(item).strip() for item in items]))
        else:
            buffer = [line.strip()]
            index += 1
            while (index < len(lines) and lines[index].strip()
                   and not starts_block(lines[index])):
                buffer.append(lines[index].strip())
                index += 1
            blocks.append(("para", " ".join(buffer)))
    return blocks



class Builder:
    """Accumulates ``word/document.xml`` content and the parts it needs."""

    def __init__(self):
        self.body = []
        self.media = []
        self.numbers = []
        self.blips = []

    def paragraph(self, text, ppr=BODY_PPR, size=None, bold=False):
        """One body paragraph with inline markdown."""
        self.body.append('<w:p><w:pPr><w:pStyle w:val="afa"/>%s</w:pPr>%s</w:p>'
                         % (ppr, runs(text, size=size, bold=bold)))

    def heading(self, text, level=1):
        """Section heading: 12 pt bold, subsection 11 pt bold."""
        if level == 1:
            ppr = ('<w:keepNext/><w:spacing w:before="280" w:after="120"/>'
                   '<w:ind w:firstLine="0"/>')
            size = 24
        else:
            ppr = ('<w:keepNext/><w:spacing w:before="200" w:after="80"/>'
                   '<w:ind w:firstLine="0"/>')
            size = 22
        self.body.append('<w:p><w:pPr><w:pStyle w:val="user3"/>%s</w:pPr>%s</w:p>'
                         % (ppr, runs(text, size=size, bold=True)))

    def caption(self, text, after="140"):
        """Table caption: 10 pt, centred, label bold as in the source."""
        self.body.append('<w:p><w:pPr><w:pStyle w:val="af9"/>'
                         '<w:keepNext/><w:spacing w:after="%s"/></w:pPr>%s</w:p>'
                         % (after, runs(text, size=20)))

    def figure(self, path, caption_text, number):
        """Centred inline picture followed by its caption."""
        width, height = png_size(path)
        cx = FIGURE_WIDTH
        cy = int(round(cx * height / width))
        rid = self.add_image(path)
        self.body.append(
            '<w:p><w:pPr><w:spacing w:before="160" w:after="80"/>'
            '<w:jc w:val="center"/></w:pPr><w:r>%s</w:r></w:p>'
            % inline_drawing(rid, cx, cy, number))
        self.body.append('<w:p><w:pPr><w:pStyle w:val="af9"/>'
                         '<w:spacing w:after="240"/></w:pPr>%s</w:p>'
                         % runs(caption_text, size=20))

    def add_image(self, path):
        """Register a PNG part and return the relationship id it gets."""
        name = "image%d.png" % (len(self.media) + 1)
        with open(path, "rb") as handle:
            self.media.append(("word/media/" + name, handle.read()))
        rid = "rId%d" % (11 + len(self.blips))
        self.blips.append((rid, "media/" + name))
        return rid

    def title(self, text, size=28):
        """Manuscript title: bold, centred, 14 pt (12 pt for the English block)."""
        self.body.append('<w:p><w:pPr><w:spacing w:before="0" w:after="200"/>'
                         '<w:jc w:val="center"/></w:pPr>%s</w:p>'
                         % runs(text, size=size, bold=True))

    def para_center(self, text, size=22, italic=False, after="60"):
        """Authors, affiliations and the correspondence line."""
        ppr = ('<w:spacing w:line="240" w:lineRule="auto" w:after="%s"/>'
               '<w:ind w:firstLine="0"/><w:jc w:val="center"/>' % after)
        self.body.append('<w:p><w:pPr><w:pStyle w:val="afa"/>%s</w:pPr>%s</w:p>'
                         % (ppr, runs(text, size=size, italic=italic)))

    def abstract(self, text, after="80"):
        """Abstract and keywords: 11 pt, justified, no first-line indent."""
        ppr = ('<w:spacing w:line="288" w:lineRule="auto" w:after="%s"/>'
               '<w:ind w:firstLine="0"/><w:jc w:val="both"/>' % after)
        self.body.append('<w:p><w:pPr><w:pStyle w:val="af8"/>%s</w:pPr>%s</w:p>'
                         % (ppr, runs(text)))

    def para_small(self, text):
        """Author biography: 10 pt, justified, no first-line indent."""
        ppr = ('<w:spacing w:line="240" w:lineRule="auto" w:after="100"/>'
               '<w:ind w:firstLine="0"/><w:jc w:val="both"/>')
        self.body.append('<w:p><w:pPr><w:pStyle w:val="af8"/>%s</w:pPr>%s</w:p>'
                         % (ppr, runs(text, size=20)))

    def equation(self, number, math):
        """Display equation: centred body, number at the right margin."""
        tabs = ('<w:tabs><w:tab w:val="center" w:pos="%d"/>'
                '<w:tab w:val="right" w:pos="%d"/></w:tabs>'
                % (TEXT_WIDTH // 2, TEXT_WIDTH))
        self.body.append(
            '<w:p><w:pPr><w:pStyle w:val="afa"/>%s'
            '<w:ind w:firstLine="0"/></w:pPr>'
            '<w:r><w:tab/></w:r>%s<w:r><w:tab/><w:t>(%d)</w:t></w:r></w:p>'
            % (tabs, math, number))

    def code(self, lines):
        """Monospaced command block with a light frame."""
        for line in lines:
            self.body.append(
                '<w:p><w:pPr>'
                '<w:pBdr><w:left w:val="single" w:sz="6" w:space="4" '
                'w:color="BFBFBF"/></w:pBdr>'
                '<w:shd w:val="clear" w:color="auto" w:fill="F5F5F5"/>'
                '<w:spacing w:line="240" w:lineRule="auto" '
                'w:before="0" w:after="0"/><w:ind w:left="284" w:firstLine="0"/>'
                '</w:pPr>'
                '<w:r><w:rPr>%s<w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr>'
                '<w:t xml:space="preserve">%s</w:t></w:r></w:p>'
                % (MONO, escape(line) if line else " "))

    def listing(self, items, style="afa", size=None, ppr=""):
        """Numbered list with its own counter; returns the numId used."""
        num_id = 101 + len(self.numbers)
        self.numbers.append(num_id)
        for item in items:
            self.body.append(
                '<w:p><w:pPr><w:pStyle w:val="%s"/>'
                '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="%d"/></w:numPr>'
                '<w:spacing w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>'
                '%s</w:pPr>%s</w:p>'
                % (style, num_id, ppr, runs(item, size=size)))

    def page_break(self):
        """Hard page break (the English block starts on a new page)."""
        self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')


def inline_drawing(rid, cx, cy, number):
    """``<w:drawing>`` with an inline picture of the given size."""
    return (
        '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        '<wp:extent cx="%d" cy="%d"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        '<wp:docPr id="%d" name="Рисунок %d"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a='
        '"http://schemas.openxmlformats.org/drawingml/2006/main" '
        'noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/'
        'main"><a:graphicData uri="http://schemas.openxmlformats.org/'
        'drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.'
        'openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
        '<pic:cNvPr id="%d" name="Рисунок %d"/><pic:cNvPicPr>'
        '<a:picLocks noChangeAspect="1"/></pic:cNvPicPr></pic:nvPicPr>'
        '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/>'
        '</a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/>'
        '<a:ext cx="%d" cy="%d"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/>'
        '</a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
        '</wp:inline></w:drawing>'
        % (cx, cy, number, number, number, number, rid, cx, cy))


def plain(cell: str) -> str:
    """Cell text with the markdown markers removed (width estimation)."""
    return re.sub(r"[`*]", "", cell)


def column_widths(rows: list, total: int) -> list:
    """Widths in twips proportional to the longest cell of each column."""
    columns = len(rows[0])
    weights = []
    for column in range(columns):
        longest = max(len(plain(row[column])) for row in rows)
        weights.append(min(max(longest, 5), 46))
    scale = total / float(sum(weights))
    widths = [int(round(weight * scale)) for weight in weights]
    widths[-1] = total - sum(widths[:-1])
    return widths


def table_xml(header: list, rows: list) -> str:
    """A ``Table Grid`` table: header bold, numbers centred, first column left."""
    size = 20 if len(header) <= 5 else 18
    widths = column_widths([header] + rows, TEXT_WIDTH)
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="afe"/>'
           '<w:tblW w:w="%d" w:type="dxa"/><w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:left w:w="57" w:type="dxa"/>'
           '<w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
           '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
           'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
           '</w:tblPr><w:tblGrid>%s</w:tblGrid>'
           % (sum(widths), "".join('<w:gridCol w:w="%d"/>' % width
                                   for width in widths))]
    for index, row in enumerate([header] + rows):
        cells = []
        for column, cell in enumerate(row):
            align = "center" if index == 0 or column else "left"
            cells.append(
                '<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>'
                '<w:p><w:pPr><w:pStyle w:val="af9"/>'
                '<w:jc w:val="%s"/></w:pPr>%s</w:p></w:tc>'
                % (widths[column], align,
                   runs(cell, size=size, bold=(index == 0))))
        out.append('<w:tr><w:trPr><w:cantSplit/></w:trPr>%s</w:tr>'
                   % "".join(cells))
    out.append('</w:tbl>')
    return "".join(out)


EQ_MAP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 8}
AFFILIATION = ("¹", "²")
CORRESPONDING = ("Ответственный", "Corresponding")
ABSTRACT = ("**Аннотация.**", "**Abstract.**")
KEYWORDS = ("**Ключевые слова:**", "**Keywords:**")
REFERENCES = ("Литература", "References")
BIOGRAPHIES = ("Об авторах", "About authors")


def render(path: str, builder: Builder, equations: dict, english=False) -> None:
    """Append one markdown manuscript to ``builder``."""
    with open(path, encoding="utf-8") as handle:
        blocks = parse(handle.read())
    base = os.path.dirname(os.path.abspath(path))
    front, section, figures = "title", "", 0
    for block in blocks:
        kind = block[0]
        if kind == "h1":
            builder.title(block[1], size=26 if english else 28)
            front = "authors"
        elif kind in ("h2", "h3"):
            builder.heading(block[1], 1 if kind == "h2" else 2)
            if block[1] in REFERENCES:
                section = "refs"
            elif block[1] in BIOGRAPHIES:
                section = "authors"
            else:
                section = "body"
        elif kind == "para":
            text = block[1]
            if front == "authors":
                builder.para_center(text, size=22)
                front = "affiliation"
            elif text.startswith(AFFILIATION):
                builder.para_center(text, size=19, italic=True)
            elif text.startswith(CORRESPONDING):
                builder.para_center(text, size=19, italic=True, after="240")
            elif text.startswith(ABSTRACT):
                builder.abstract(text)
            elif text.startswith(KEYWORDS):
                builder.abstract(text, after="200")
            elif CAPTION.match(text):
                builder.caption(text)
            elif section == "authors":
                builder.para_small(text)
            else:
                builder.paragraph(text)
        elif kind == "table":
            builder.body.append(table_xml(block[1][0], block[1][1]))
        elif kind == "equation":
            if EQ_MAP[block[1]] not in equations:
                raise SystemExit("equation (%d) missing from the template"
                                 % EQ_MAP[block[1]])
            builder.equation(block[1], equations[EQ_MAP[block[1]]])
        elif kind == "image":
            figures += 1
            builder.figure(os.path.join(base, block[2]), block[1], figures)
        elif kind == "list":
            if section == "refs":
                builder.listing(block[1], style="af8", size=20)
            else:
                builder.listing(block[1])
        elif kind == "code":
            builder.code(block[1])


def write_part(package: zipfile.ZipFile, name: str, data: bytes) -> None:
    """Write one part with a fixed timestamp so the build is reproducible."""
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    package.writestr(info, data)


def build_rels(original: bytes, blips: list) -> str:
    """Relationships of the template with the image entries replaced."""
    text = original.decode("utf-8")
    text = re.sub(r'<Relationship Id="rId\d+" Type="[^"]*/image" '
                  r'Target="[^"]*"/>', "", text)
    extra = "".join(
        '<Relationship Id="%s" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/image" Target="%s"/>'
        % (rid, target) for rid, target in blips)
    return text.replace("</Relationships>", extra + "</Relationships>")


def add_numbers(original: bytes, num_ids: list) -> str:
    """Add one independent counter per numbered list of the new document."""
    text = original.decode("utf-8")
    extra = "".join(
        '<w:num w:numId="%d"><w:abstractNumId w:val="1"/>'
        '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>'
        '</w:num>' % num_id for num_id in num_ids)
    return text.replace("</w:numbering>", extra + "</w:numbering>")


def assemble(parts: dict, builder: Builder, out: str) -> None:
    """Write the package: template parts untouched, our document in place."""
    head, _body, sect = split_document(parts["word/document.xml"])
    payload = {
        "word/document.xml":
            (head + "".join(builder.body) + sect).encode("utf-8"),
        "word/_rels/document.xml.rels":
            build_rels(parts["word/_rels/document.xml.rels"],
                       builder.blips).encode("utf-8"),
        "word/numbering.xml":
            add_numbers(parts["word/numbering.xml"],
                        builder.numbers).encode("utf-8"),
    }
    for name, data in builder.media:
        payload[name] = data
    stale = [name for name in parts if name.startswith("word/media/")
             and name not in payload]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        for name in parts:
            if name not in stale:
                write_part(package, name, payload.get(name, parts[name]))
        for name in payload:
            if name not in parts:
                write_part(package, name, payload[name])


def omml_text(paragraph: str) -> str:
    """Text of the OMML objects of one paragraph (the formula itself)."""
    return "".join(MATHTEXT.findall(paragraph))


def document_text(xml: str) -> str:
    """Plain text of a document part with the whitespace collapsed."""
    paragraphs = re.findall(r"<w:p\b.*?</w:p>", xml, re.S)
    text = " ".join("".join(TEXT.findall(part)) for part in paragraphs)
    return re.sub(r"\s+", " ", text)


def table_cells(paths: list) -> list:
    """Every table cell of the given markdown files, normalised."""
    cells = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for block in parse(handle.read()):
                if block[0] != "table":
                    continue
                header, rows = block[1]
                for row in [header] + rows:
                    for cell in row:
                        clean = " ".join(
                            cell.replace("**", "").replace("`", "").split())
                        if clean:
                            cells.append(clean)
    return cells


def audit(path: str, builder: Builder, cells: list) -> list:
    """Post-build checks: content present, no meta text, expected structure."""
    problems = []
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml").decode("utf-8")
        media = [name for name in package.namelist()
                 if name.startswith("word/media/")]
    text = document_text(xml)
    for banned in BANNED:
        if banned.lower() in text.lower():
            problems.append("meta text survived: %r" % banned)
    for cell in cells:
        if cell not in text:
            problems.append("table cell missing: %r" % cell[:60])
    paragraphs = re.findall(r"<w:p\b.*?</w:p>", xml, re.S)
    numbered = [(int(number), omml_text(part)) for part in paragraphs
                for number in re.findall(r"<w:tab/><w:t>\((\d)\)</w:t>", part)]
    if [number for number, _math in numbered] != [1, 2, 3, 4, 5, 6]:
        problems.append("numbered equations are %s, expected 1..6"
                        % [number for number, _math in numbered])
    for number, math in numbered:
        if not math.strip():
            problems.append("equation (%d) has no formula" % number)
    blips = xml.count("<a:blip r:embed=")
    if len(media) != 4 or blips != 4:
        problems.append("expected 4 figures, found %d parts / %d blips"
                        % (len(media), blips))
    for num_id in builder.numbers[-2:]:
        count = xml.count('<w:numId w:val="%d"/>' % num_id)
        if count != 18:
            problems.append("numId %d has %d items, expected 18"
                            % (num_id, count))
    return problems


def main(argv=None) -> int:
    """Build the docx and, with ``--audit``, verify what was written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ru", default=RU_MD)
    parser.add_argument("--en", default=EN_MD)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)

    parts = read_package(args.source)
    equations = source_equations(split_document(parts["word/document.xml"])[1])
    builder = Builder()
    render(args.ru, builder, equations)
    builder.page_break()
    render(args.en, builder, equations, english=True)
    assemble(parts, builder, args.out)

    tables = sum(1 for part in builder.body if part.startswith("<w:tbl>"))
    print("wrote %s (%d bytes: %d tables, %d figures, 6 equations, "
          "18 + 18 references)"
          % (os.path.relpath(args.out, REPO_ROOT), os.path.getsize(args.out),
             tables, len(builder.media)))

    if args.audit:
        problems = audit(args.out, builder, table_cells([args.ru, args.en]))
        for problem in problems:
            print("  " + problem)
        if problems:
            print("%d problem(s)" % len(problems))
            return 1
        print("audit passed: no meta text, every table cell present, "
              "6 numbered equations, 4 figures, 18 + 18 references")
    return 0


if __name__ == "__main__":
    sys.exit(main())



