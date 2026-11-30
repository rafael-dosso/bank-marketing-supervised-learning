"""Gera reports/relatorio.pdf a partir de reports/sections/*.md.

Markdown (markdown-it-py) + fórmulas $...$ / $$...$$ (latex2mathml -> MathML, renderizado
nativamente pelo Chrome) + Chrome headless para imprimir o PDF. Sem LaTeX/pandoc.
Uso: uv run python src/build_report.py
"""
import re
import shutil
import subprocess
import sys

from latex2mathml.converter import convert as tex2mathml
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

import config

REPORTS = config.ROOT / "reports"
SECTIONS = REPORTS / "sections"
HTML = REPORTS / "_relatorio.html"
PDF = REPORTS / "relatorio.pdf"

CSS = """
@page { size: A4; margin: 16mm 17mm; }
body { font-family: 'Latin Modern Roman', 'STIX Two Text', Georgia, 'DejaVu Serif', serif;
       font-size: 10pt; line-height: 1.28; text-align: justify; color: #111; }
h1 { font-size: 16pt; margin: 22pt 0 6pt; break-after: avoid; }
h2 { font-size: 13pt; margin: 14pt 0 4pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 10pt 0 3pt; break-after: avoid; }
table { border-collapse: collapse; margin: 8pt auto; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 0.6pt solid #888; padding: 2.5pt 7pt; text-align: center; }
th { background: #eee; }
img { max-width: 100%; max-height: 5.6cm; object-fit: contain; display: block; margin: 8pt auto; break-inside: avoid; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2pt; }
pre { background: #f3f3f3; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; break-inside: avoid; }
blockquote { border-left: 2.5pt solid #bbb; margin: 6pt 0; padding: 0 10pt; color: #333; }
math[display="block"] { display: block; margin: 7pt 0; }
.row { display: flex; gap: 3mm; justify-content: center; break-inside: avoid; }
.row img { max-width: 49%; max-height: 7cm; margin: 4pt 0; }
.cover { text-align: center; margin-top: 60mm; break-after: page; }
.cover h1 { font-size: 22pt; }
.todo { background: #fff3b0; padding: 0 2pt; }
"""


# latex2mathml transforma 0{,}5 em <mn>0</mn><mo>,</mo><mn>5</mn>, e o Chrome põe um espaço
# depois da vírgula ("0, 5"). Juntamos de volta num número só.
DECIMAL = re.compile(r"<mn>(\d+)</mn><mrow><mo>&#x0002C;</mo></mrow><mn>(\d+)</mn>")


def make_md() -> MarkdownIt:
    def render_math(content: str, display: bool) -> str:
        try:
            html = tex2mathml(content, display="block" if display else "inline")
            return DECIMAL.sub(r"<mn>\1,\2</mn>", html)
        except Exception as e:  # fórmula inválida: mostra o texto cru, não aborta
            print(f"[aviso] fórmula não convertida ({e}): {content[:60]}")
            return f"<code>{content}</code>"

    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    md.use(dollarmath_plugin, allow_space=True, allow_digits=True, double_inline=False)
    md.add_render_rule("math_inline", lambda self, t, i, o, e: render_math(t[i].content, False))
    md.add_render_rule("math_inline_double", lambda self, t, i, o, e: render_math(t[i].content, True))
    md.add_render_rule("math_block", lambda self, t, i, o, e: render_math(t[i].content, True))
    md.add_render_rule("math_block_label", lambda self, t, i, o, e: render_math(t[i].content, True))
    return md


def build_html() -> str:
    parts = sorted(SECTIONS.glob("*.md"))
    if not parts:
        sys.exit(f"Nenhuma seção em {SECTIONS}")
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    text = re.sub(r"\[A PREENCHER[^\]]*\]", lambda m: f'<span class="todo">{m.group(0)}</span>', text)
    body = make_md().render(text)
    return (f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
            f"<title>Projeto Final — MC886</title><style>{CSS}</style></head><body>{body}</body></html>")


def find_chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if path := shutil.which(name):
            return path
    sys.exit("Chrome/Chromium não encontrado no PATH.")


def main() -> None:
    HTML.write_text(build_html(), encoding="utf-8")
    cmd = [find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    print(f"PDF gerado: {PDF} ({PDF.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
