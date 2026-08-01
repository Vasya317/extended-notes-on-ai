# -*- coding: utf-8 -*-
"""Reproducible bilingual release PDF builder.

Renders the two authoritative Markdown editions of the book into A4 book-layout
PDFs through a single configuration-driven pipeline (Markdown -> HTML -> headless
Chromium print-to-PDF -> pypdf metadata pass).

Release order is fixed: the English edition v1.0 is the primary/first edition and
the Russian edition v6 is second.  Both editions share one implementation; every
language-specific string lives in EDITIONS below.

Usage:
    python scripts/build_pdfs.py            # build every edition, in release order
    python scripts/build_pdfs.py en         # build one edition by key
"""

import hashlib
import io
import html as ihtml
import json
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "output", "pdf")
TMP_DIR = os.path.join(ROOT, "tmp", "pdfs")

MARGIN = {"top": "18mm", "bottom": "18mm", "left": "18mm", "right": "18mm"}
SIDE_MARGIN = "18mm"

# --------------------------------------------------------------------------
# Edition configuration.  English edition v1.0 first, Russian edition v6 second.
# --------------------------------------------------------------------------
EDITIONS = [
    {
        "key": "en",
        "order": 1,
        "lang": "en",
        "source": os.path.join(ROOT, "extended_notes_on_ai_en_v1.0.md"),
        "pdf": os.path.join(OUT_DIR, "extended_notes_on_ai_en_v1.0.pdf"),
        "version": "v1.0",
        "edition_label": "English edition v1.0",
        # Exact footer string required by the release contract.
        "footer": "Extended Notes on AI · English v1.0",
        "header": "English edition v1.0",
        "toc_title": "Contents",
        "release_line": "Release editions: English edition v1.0 (primary), Russian edition v6",
        "part_re": r"^Part\s+[IVX]+\.",
        "markers": {
            "found": "[Foundation",
            "eng": "Engineering Practice",
            "market": "Market Snapshot",
        },
        "meta": {
            "title": "Extended Notes on AI",
            "author": "Vasily Stodolsky",
            "subject": (
                "Extended Notes on AI - English edition v1.0, the primary release "
                "edition; the Russian edition v6 is the second edition."
            ),
            "keywords": (
                "AI, neural networks, transformer, inference, RAG, agents, "
                "English edition v1.0, Russian edition v6"
            ),
        },
    },
    {
        "key": "ru",
        "order": 2,
        "lang": "ru",
        "source": os.path.join(ROOT, "extended_notes_on_ai_ru_v6.md"),
        "pdf": os.path.join(OUT_DIR, "extended_notes_on_ai_ru_v6.pdf"),
        "version": "v6",
        "edition_label": "Русское издание v6",
        # Exact footer string required by the release contract.
        "footer": (
            "Расширенный конспект по "
            "искусственному интеллекту"
            " · Русское издание v6"
        ),
        "header": "Русское издание v6",
        "toc_title": "Содержание",
        # English edition is named first, as the primary release edition.
        "release_line": (
            "Издания релиза: "
            "Английское издание v1.0 "
            "(основное), "
            "Русское издание v6"
        ),
        "part_re": r"^Часть\s+[IVX]+\.",
        "markers": {
            "found": "[Фундамент",
            "eng": "Инженерная практика",
            "market": "Снимок рынка",
        },
        "meta": {
            "title": "Расширенный конспект по искусственному интеллекту",
            "author": "Vasily Stodolsky",
            "subject": (
                "Расширенный конспект по искусственному интеллекту - "
                "Русское издание v6; "
                "основное издание релиза - "
                "Английское издание v1.0."
            ),
            "keywords": (
                "ИИ, нейросети, transformer, "
                "инференс, RAG, "
                "агенты, English edition v1.0, Russian edition v6"
            ),
        },
    },
]

CREATOR = "build_pdfs.py - headless Chromium print-to-PDF"

CSS = r"""
@page{size:A4}
:root{--fg:#16181d;--mut:#5d626b;--line:#d5d8dd;--card:#f5f7fa;--cardline:#b9c2ce;--acc:#1b4f8a}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{color:var(--fg);font:10.2pt/1.5 Georgia,"PT Serif","Times New Roman",serif;
 hyphens:auto;-webkit-hyphens:auto;
 -webkit-print-color-adjust:exact;print-color-adjust:exact}
h1,h2,h3,h4{font-family:"Segoe UI",system-ui,sans-serif;font-weight:600;
 break-after:avoid;page-break-after:avoid;overflow-wrap:break-word}
h2{font-size:1.6em;margin:0 0 .8em;padding-bottom:.3em;border-bottom:2.5px solid var(--acc);
 break-before:page;page-break-before:always}
/* section transition: a Part opener is a full visual break, not just a heading */
h2.part{font-size:2.15em;line-height:1.18;border-bottom:none;padding:0 0 .55em;
 margin:22mm 0 1.1em;border-top:3px solid var(--acc);padding-top:.55em;
 color:var(--acc);letter-spacing:-.005em}
h2.part+p{font-size:.97em;color:var(--mut);border-left:3px solid var(--cardline);
 padding-left:.8em;text-align:left}
h3{font-size:1.34em;margin:1.7em 0 .6em;color:var(--acc);padding-left:.5em;
 border-left:4px solid var(--acc);line-height:1.25}
h4{font-size:1.02em;font-weight:700;margin:1.25em 0 .35em;color:#2a2f38;letter-spacing:.005em}
h4::before{content:"";display:inline-block;width:.42em;height:.42em;margin-right:.5em;
 vertical-align:.12em;background:var(--acc);border-radius:1px;opacity:.65}
p{margin:.45em 0;text-align:justify;orphans:2;widows:2}
a{color:var(--acc);text-decoration:none}
code{font:.86em/1.4 Consolas,"Courier New",monospace;background:#eceff3;
 padding:.08em .28em;border-radius:3px;overflow-wrap:break-word}
pre{background:#f4f6f8;border:1px solid var(--line);border-left:3px solid var(--acc);
 padding:.7em .9em;margin:.8em 0;break-inside:avoid;page-break-inside:avoid;
 white-space:pre-wrap;overflow-wrap:break-word}
/* a listing taller than one page must flow, otherwise Chromium clips its tail */
pre.tall{break-inside:auto;page-break-inside:auto}
pre code{background:none;padding:0;font-size:.82em;white-space:pre-wrap}
blockquote{margin:.75em 0;padding:.6em .85em;background:var(--card);border:1px solid var(--cardline);
 border-left:4px solid var(--acc);border-radius:4px;break-inside:avoid;page-break-inside:avoid}
blockquote p{margin:.26em 0;text-align:left;font-size:.94em}
blockquote p:first-child{margin-top:0}blockquote p:last-child{margin-bottom:0}
/* card-level color semantics: the color encodes the kind of knowledge */
blockquote.c-core  {border-left-color:#1b4f8a;border-color:#c3cfdd;background:#f3f6fa}
blockquote.c-base  {border-left-color:#0f6f6a;border-color:#bcd4d2;background:#f1f7f6}
blockquote.c-short {border-left-color:#1b4f8a;border-color:#d3dce7;background:#f8fafc;
 border-left-style:dashed}
blockquote.c-eng2  {border-left-color:#8a5a2b;border-color:#dfcbb4;background:#faf6f0}
blockquote.c-app   {border-left-color:#5b3f8a;border-color:#cfc4de;background:#f7f4fb}
blockquote.c-found {border-left-color:#2f6b3a;border-color:#c2d5c5;background:#f2f7f2}
blockquote.c-eng   {border-left-color:#96601a;border-color:#e0d0b4;background:#faf6ee}
blockquote.c-market{border-left-color:#7a3b5e;border-color:#dcc6d1;background:#faf3f6}
blockquote.c-core   p > strong:first-child{color:#1b4f8a}
blockquote.c-base   p > strong:first-child{color:#0f6f6a}
blockquote.c-short  p > strong:first-child{color:#1b4f8a}
blockquote.c-eng2   p > strong:first-child{color:#8a5a2b}
blockquote.c-app    p > strong:first-child{color:#5b3f8a}
blockquote.c-found  p > strong:first-child{color:#2f6b3a}
blockquote.c-eng    p > strong:first-child{color:#96601a}
blockquote.c-market p > strong:first-child{color:#7a3b5e}
blockquote span[id^="t"] strong{color:inherit}
table{border-collapse:collapse;width:100%;margin:.9em 0;font-size:.86em;table-layout:auto}
th,td{border:1px solid var(--line);padding:.35em .5em;text-align:left;vertical-align:top;
 overflow-wrap:break-word;word-break:normal}
th{background:#eceff3;font-family:"Segoe UI",system-ui,sans-serif;font-size:.95em}
thead{display:table-header-group}
tr{break-inside:avoid;page-break-inside:avoid}
td code,th code{font-size:.9em;padding:0 .15em;overflow-wrap:anywhere}
ol,ul{padding-left:1.5em;margin:.5em 0}li{margin:.25em 0}
em{color:var(--mut)}
hr{border:none;border-top:1px solid var(--line);margin:1.4em 0}
/* title page */
.title-page{min-height:236mm;display:flex;flex-direction:column;justify-content:center;
 text-align:center;break-after:page;page-break-after:always;
 hyphens:none;-webkit-hyphens:none}
.title-page h1{font-family:"Segoe UI",system-ui,sans-serif;font-size:2.6em;line-height:1.14;
 font-weight:600;margin:0 0 .45em;border:none;color:var(--fg)}
.title-page .rule{width:34mm;height:3px;background:var(--acc);margin:0 auto 1.5em}
.title-page .sub{font-size:1.1em;color:var(--mut);font-style:italic;margin:0 auto 2.6em;
 max-width:27em;line-height:1.5}
.title-page .meta{font-size:.95em;color:var(--mut);line-height:1.85}
.title-page .meta p{text-align:center;margin:.55em 0}
.title-page .meta strong{color:var(--fg);font-weight:600}
.title-page .release{margin-top:2.8em;font-family:"Segoe UI",system-ui,sans-serif;
 font-size:.82em;color:var(--mut);letter-spacing:.02em;
 border-top:1px solid var(--line);padding-top:1.1em;max-width:32em;
 margin-left:auto;margin-right:auto}
/* generated navigation */
.toc{break-after:page;page-break-after:always}
.toc h2{break-before:auto;page-break-before:auto}
.toc ul{list-style:none;padding:0;margin:0;font-family:"Segoe UI",system-ui,sans-serif}
.toc li{margin:.12em 0;font-size:.9em}
.toc li.l2{margin-top:.85em;font-weight:600;font-size:.98em;color:var(--acc)}
.toc li.l3{padding-left:1.4em;font-weight:400}
.toc a{color:var(--fg)}
.toc li.l2 a{color:var(--acc)}
"""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def markdown_to_body(text, ed):
    """Convert one edition's Markdown body to classified HTML."""
    import markdown

    stats = {}

    # pandoc span anchors: [text]{#id} -> <span id="id">text</span>
    def span(m):
        inner = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", m.group(1))
        return '<span id="%s">%s</span>' % (m.group(2), inner)

    text, stats["span_anchors"] = re.subn(
        r"\[([^\[\]]*(?:\[[^\]]*\][^\[\]]*)*)\]\{#([a-z0-9\-]+)\}", span, text
    )
    # pandoc heading anchors: ## Title {#id} -> attr_list syntax
    text, stats["heading_ids"] = re.subn(
        r"^(#{1,6} .+?) \{#([a-z0-9\-]+)\}\s*$", r"\1 {: #\2 }", text, flags=re.M
    )
    # build-only markers carry no reader-facing content
    text = re.sub(r"^<!-- REGISTRY_ROWS_(?:START|END) -->\n", "", text, flags=re.M)
    text = re.sub(r"^<!-- DIAGRAM: [a-z\-]+ -->\n", "", text, flags=re.M)

    # adjacent callouts must stay separate blocks, not one merged quote
    lines, out = text.split("\n"), []
    for line in lines:
        if line.startswith("> ") and out and out[-1].strip() == "":
            k = len(out) - 1
            while k >= 0 and out[k].strip() == "":
                k -= 1
            if k >= 0 and out[k].startswith(">"):
                out += ["<!-- -->", ""]
        out.append(line)
    text = "\n".join(out)

    body = markdown.markdown(
        text, extensions=["tables", "attr_list", "fenced_code", "sane_lists"]
    )

    mk = ed["markers"]

    def classify(m):
        inner = m.group(1)
        head = inner[:400]  # the block type is decided by its opening
        anchor = re.search(r'<span id="(t[0-9a-z\-]+)"', head)
        if anchor:
            a = anchor.group(1)
            if a.endswith("-kratko"):
                cls = "c-short"
            elif a.startswith("t0-"):
                cls = "c-base"
            elif a.startswith("t2-"):
                cls = "c-eng2"
            elif a.startswith("t3-"):
                cls = "c-app"
            else:
                cls = "c-core"
        elif mk["found"] in head:
            cls = "c-found"
        elif mk["eng"] in head:
            cls = "c-eng"
        elif mk["market"] in head:
            cls = "c-market"
        else:
            cls = "c-plain"
        return '<blockquote class="%s">%s</blockquote>' % (cls, inner)

    body, stats["cards"] = re.subn(
        r"<blockquote>(.*?)</blockquote>", classify, body, flags=re.S
    )

    # a listing taller than a printed page must be allowed to break
    def tall_pre(m):
        inner = m.group(1)
        tag = '<pre class="tall">' if inner.count("\n") > 38 else "<pre>"
        return tag + inner + "</pre>"

    body = re.sub(r"<pre>(.*?)</pre>", tall_pre, body, flags=re.S)
    stats["tall_pre"] = body.count('<pre class="tall">')

    # Part openers get the section-transition treatment
    part_re = re.compile(ed["part_re"])

    def mark_part(m):
        plain = re.sub(r"<[^>]+>", "", m.group(2))
        if part_re.match(plain.strip()):
            attrs = m.group(1) or ""
            return "<h2 class=\"part\"%s>%s</h2>" % (attrs, m.group(2))
        return m.group(0)

    body, stats["part_openers"] = re.subn(
        r"<h2([^>]*)>(.+?)</h2>", mark_part, body, flags=re.S
    )
    stats["part_openers"] = body.count('<h2 class="part"')
    return body, stats


def build_toc(body, stats):
    """Generated navigation: every h2, plus h3 that carry an explicit source id."""
    toc, auto = [], 0
    for hm in re.finditer(r'<h([23])((?: [^>]*)?)>(.+?)</h\1>', body, flags=re.S):
        lvl = int(hm.group(1))
        attrs, inner = hm.group(2), hm.group(3)
        idm = re.search(r'id="([^"]+)"', attrs)
        hid = idm.group(1) if idm else None
        txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", inner)).strip()
        if lvl == 3 and not hid:
            continue  # h3 inside the book's own contents/map sections
        if not hid:
            hid = "nav-h%d" % auto
            auto += 1
            body = body.replace(hm.group(0),
                                '<h%d id="%s"%s>%s</h%d>' % (lvl, hid, attrs, inner, lvl), 1)
        toc.append((lvl, hid, txt))
    stats["toc_entries"] = len(toc)
    stats["auto_ids"] = auto
    html = "\n".join(
        '<li class="l%d"><a href="#%s">%s</a></li>' % (l, i, ihtml.escape(t))
        for l, i, t in toc
    )
    return body, html


def split_front_matter(text):
    """Pull the title block (h1, subtitle, metadata) out of the body flow."""
    m = re.match(r"^# (?P<title>.+?)\n\n\*(?P<sub>.+?)\*\n\n(?P<meta>.*?)(?=\n## )",
                 text, re.S)
    if not m:
        raise SystemExit("front matter not recognised")
    return m.group("title").strip(), m.group("sub").strip(), m.group("meta").strip(), text[m.end():]


def build_html(ed):
    import markdown

    src_text = open(ed["source"], encoding="utf-8").read()
    title, subtitle, meta_md, rest = split_front_matter(src_text)
    if title != ed["meta"]["title"]:
        raise SystemExit("title mismatch: %r vs configured %r" % (title, ed["meta"]["title"]))

    body, stats = markdown_to_body(rest, ed)
    body, toc_html = build_toc(body, stats)

    meta_html = markdown.markdown(meta_md, extensions=["attr_list"])

    page = """<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8">
<title>{title}</title>
<meta name="author" content="{author}">
<style>{css}</style></head><body>
<section class="title-page">
  <h1>{title}</h1>
  <div class="rule"></div>
  <div class="sub">{sub}</div>
  <div class="meta">{meta}</div>
  <div class="release">{release}</div>
</section>
<nav class="toc"><h2>{toc_title}</h2><ul>
{toc}
</ul></nav>
{body}
</body></html>""".format(
        lang=ed["lang"],
        title=ihtml.escape(title),
        author=ihtml.escape(ed["meta"]["author"]),
        css=CSS,
        sub=ihtml.escape(subtitle),
        meta=meta_html,
        release=ihtml.escape(ed["release_line"]),
        toc_title=ihtml.escape(ed["toc_title"]),
        toc=toc_html,
        body=body,
    )
    return page, stats


def validate_anchors(page, stats):
    ids = set(re.findall(r'\sid="([^"]+)"', page))
    targets = set(re.findall(r'href="#([^"]+)"', page))
    broken = sorted(targets - ids)
    stats["html_ids"] = len(ids)
    stats["internal_targets"] = len(targets)
    stats["broken_targets"] = broken
    stats["external_links"] = len(set(re.findall(r'href="(https?://[^"]+)"', page)))
    if broken:
        raise SystemExit("broken internal targets: %s" % broken[:20])


def chrome_templates(ed):
    header = (
        '<div style="width:100%;font-family:\'Segoe UI\',system-ui,sans-serif;'
        "font-size:7.5pt;color:#9096a0;padding:0 " + SIDE_MARGIN + ';text-align:right;">'
        "<span>" + ihtml.escape(ed["header"]) + "</span></div>"
    )
    footer = (
        '<div style="width:100%;font-family:\'Segoe UI\',system-ui,sans-serif;'
        "font-size:8pt;color:#767b84;padding:0 " + SIDE_MARGIN + ";"
        'display:flex;justify-content:space-between;align-items:center;">'
        "<span>" + ihtml.escape(ed["footer"]) + "</span>"
        '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span>'
        "</div>"
    )
    return header, footer


CHROMIUM_FALLBACKS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def launch_chromium(p, info):
    """Headless Chromium: bundled build first, then a locally installed one.

    Nothing here downloads a browser; the fallbacks reuse what is already on the
    machine so the build stays offline.
    """
    try:
        info["chromium"] = "playwright-bundled"
        return p.chromium.launch(headless=True)
    except Exception as exc:
        info["chromium_bundled_error"] = str(exc).splitlines()[0]
    for exe in CHROMIUM_FALLBACKS:
        if os.path.exists(exe):
            info["chromium"] = exe
            return p.chromium.launch(headless=True, executable_path=exe)
    raise SystemExit("no headless Chromium available")


def render(ed, html_path, main_pdf, plain_pdf):
    """Two prints of the same HTML: with running head/foot, and bare (for page 1)."""
    from playwright.sync_api import sync_playwright

    header, footer = chrome_templates(ed)
    url = "file:///" + html_path.replace("\\", "/")
    info = {}
    with sync_playwright() as p:
        browser = launch_chromium(p, info)
        page = browser.new_page()
        page.goto(url, wait_until="load")
        page.emulate_media(media="print")
        common = dict(format="A4", print_background=True, margin=MARGIN)
        kw = dict(common, path=main_pdf, display_header_footer=True,
                  header_template=header, footer_template=footer)
        try:
            page.pdf(outline=True, tagged=True, **kw)
            info["outline_requested"] = True
        except TypeError:
            page.pdf(**kw)
            info["outline_requested"] = False
        # identical layout, no running head/foot: supplies the clean title page
        page.pdf(path=plain_pdf, display_header_footer=False, **common)
        browser.close()
    return info


def finalize(ed, main_pdf, plain_pdf, out_pdf, info):
    """Swap in the chrome-free first page, then write document metadata."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject, TextStringObject, BooleanObject, DictionaryObject

    main = PdfReader(main_pdf)
    plain = PdfReader(plain_pdf)
    info["pages"] = len(main.pages)
    info["pages_plain"] = len(plain.pages)

    writer = PdfWriter(clone_from=main_pdf)
    info["title_chrome_suppressed"] = False
    if len(plain.pages) == len(main.pages):
        try:
            src, dst = plain.pages[0], writer.pages[0]
            dst[NameObject("/Contents")] = src.raw_get("/Contents").clone(writer)
            dst[NameObject("/Resources")] = src.raw_get("/Resources").clone(writer)
            info["title_chrome_suppressed"] = True
        except Exception as exc:  # keep the running head/foot rather than lose the page
            info["title_chrome_error"] = repr(exc)
    else:
        info["title_chrome_error"] = "pagination differs between the two prints"

    m = ed["meta"]
    writer.add_metadata({
        "/Title": m["title"],
        "/Author": m["author"],
        "/Subject": m["subject"],
        "/Keywords": m["keywords"],
        "/Creator": CREATOR,
        "/Producer": CREATOR,
    })
    root = writer.root_object
    root[NameObject("/Lang")] = TextStringObject(ed["lang"])
    vp = DictionaryObject()
    vp[NameObject("/DisplayDocTitle")] = BooleanObject(True)
    root[NameObject("/ViewerPreferences")] = vp

    with open(out_pdf, "wb") as fh:
        writer.write(fh)

    check = PdfReader(out_pdf)
    info["final_pages"] = len(check.pages)

    def count_outline(node):
        total = 0
        for item in node:
            if isinstance(item, list):
                total += count_outline(item)
            else:
                total += 1
        return total

    try:
        info["outline_items"] = count_outline(check.outline)
    except Exception:
        info["outline_items"] = 0
    info["link_annots"] = sum(
        1 for pg in check.pages for a in (pg.get("/Annots") or [])
        if a.get_object().get("/Subtype") == "/Link"
    )
    info["size_bytes"] = os.path.getsize(out_pdf)
    info["sha256"] = sha256_file(out_pdf)
    return info


def build(ed):
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    before = sha256_file(ed["source"])
    print("[%s] source %s" % (ed["key"], os.path.basename(ed["source"])))
    print("[%s] sha256 before %s" % (ed["key"], before))

    page, stats = build_html(ed)
    validate_anchors(page, stats)

    html_path = os.path.join(TMP_DIR, "%s_book.html" % ed["key"])
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(page)
    stats["html_bytes"] = os.path.getsize(html_path)
    print("[%s] html %s bytes; %s" % (ed["key"], format(stats["html_bytes"], ","),
                                      json.dumps({k: v for k, v in stats.items()
                                                  if k != "broken_targets"},
                                                 ensure_ascii=False)))

    main_pdf = os.path.join(TMP_DIR, "%s_main.pdf" % ed["key"])
    plain_pdf = os.path.join(TMP_DIR, "%s_plain.pdf" % ed["key"])
    info = render(ed, html_path, main_pdf, plain_pdf)
    info = finalize(ed, main_pdf, plain_pdf, ed["pdf"], info)

    after = sha256_file(ed["source"])
    if after != before:
        raise SystemExit("source changed during build: %s" % ed["source"])
    info["source_sha256"] = after
    print("[%s] %s" % (ed["key"], json.dumps(info, ensure_ascii=False)))
    for tmp in (main_pdf, plain_pdf):
        try:
            os.remove(tmp)
        except OSError:
            pass
    return {"edition": ed["key"], "order": ed["order"], "pdf": ed["pdf"],
            "stats": stats, "info": info}


def main(argv):
    wanted = argv[1:]
    editions = [e for e in EDITIONS if not wanted or e["key"] in wanted]
    results = [build(e) for e in sorted(editions, key=lambda e: e["order"])]
    report = os.path.join(TMP_DIR, "build_report.json")
    with open(report, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("report: %s" % report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
