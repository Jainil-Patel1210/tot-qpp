"""Convert the checked report to a self-contained IEEEtran LaTeX source.

All prose and table cells come from the approved Word draft. The two figures
are drawn directly in TikZ so the .tex needs no separate images or .bib file.
"""
import hashlib
import json
import re
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/report/IR_Project_Report_Draft.docx'
OUT = ROOT / 'docs/report/latex'
OUT.mkdir(exist_ok=True)
doc = Document(SOURCE)
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}


def escape(text, citations=True):
    """Escape prose while retaining native links, citations and line breaks."""
    tokens = []
    def protect(value):
        tokens.append(value)
        return chr(0xE000 + len(tokens)-1)
    def url(match):
        raw = match.group()
        tail = '.' if raw.endswith('.') else ''
        raw = raw.rstrip('.')
        return protect(r'\url{' + raw + '}') + tail
    text = re.sub(r'https?://\S+', url, text)
    text = re.sub(r'\b(?:results|scripts|notebooks)/[\w./-]+',
                  lambda m: protect(r'\nolinkurl{' + m.group() + '}'), text)
    text = re.sub(r'\b[a-f0-9]{40,64}\b',
                  lambda m: protect(r'\texttt{' + m.group() + '}'), text)
    if citations:
        text = re.sub(r'\[(\d{1,2})\]', lambda m: protect(r'\cite{ref'+m[1]+'}'), text)
    mapping = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
               '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}',
               '^': r'\textasciicircum{}', '\u2013': '--', '\u2014': '---',
               '\u2212': '-', '\u00fc': r'\"{u}', '\n': ' '}
    text = ''.join(mapping.get(c, c) for c in text)
    for i, token in enumerate(tokens):
        text = text.replace(chr(0xE000+i), token)
    return text


def table_tex(table, caption, number):
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    n = len(rows[0])
    layout = '@{}YrY@{}' if number == 1 else '@{}Y' + 'r'*(n-1) + '@{}'
    lines = [r'\begin{table}[!t]', r'\caption{'+escape(caption)+'}',
             r'\label{tab:'+str(number)+'}', r'\centering\footnotesize',
             r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.12}',
             r'\begin{tabularx}{\columnwidth}{'+layout+'}', r'\toprule']
    for i, row in enumerate(rows):
        values = [escape(cell, citations=False) for cell in row]
        if i == 0:
            values = [r'\textbf{'+v+'}' for v in values]
        lines.append(' & '.join(values)+r' \\')
        if i == 0:
            lines.append(r'\midrule')
    lines.extend([r'\bottomrule', r'\end{tabularx}', r'\end{table}'])
    return '\n'.join(lines)


def difference_figure():
    ridge = json.loads((ROOT/'results/variants/targeted-supervised-dev-metrics.json').read_text())
    held = json.loads((ROOT/'results/heldout/heldout-batch-01-frozen-selector-metrics.json').read_text())
    rrf = json.loads((ROOT/'results/heldout/heldout-batch-01-rrf-metrics.json').read_text())
    values = [
        ('Dev: selector - desc.', ridge['dev_paired_vs_fixed_description']['mean_DCG_difference'], ridge['dev_paired_vs_fixed_description']['bootstrap_95_percentile']),
        ('New: selector - desc.', held['paired_vs_fixed_description']['mean_DCG_difference'], held['paired_vs_fixed_description']['bootstrap_95_percentile']),
        ('New: RRF - selector', rrf['paired_comparisons']['fixed_rrf_vs_frozen_selector']['DCG']['mean_difference'], rrf['paired_comparisons']['fixed_rrf_vs_frozen_selector']['DCG']['paired_bootstrap_95pct_CI']),
        ('New: RRF - desc.', rrf['paired_comparisons']['fixed_rrf_vs_fixed_description']['DCG']['mean_difference'], rrf['paired_comparisons']['fixed_rrf_vs_fixed_description']['DCG']['paired_bootstrap_95pct_CI']),
    ]
    x = lambda v: 3.65 + (v+.02)/.09*4.9
    lines = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize]',
             rf'\draw[gray,dashed,thin] ({x(0):.5f},.7)--({x(0):.5f},4.4);',
             r'\draw[thin] (3.65,.7)--(8.55,.7);']
    for i, (label, value, ci) in enumerate(values):
        y = 4-i
        color = 'navy' if i<2 else 'tealplot'
        lines.extend([rf'\node[anchor=east] at (3.45,{y}) {{{escape(label)}}};',
                      rf'\draw[{color},line width=.7pt] ({x(ci[0]):.5f},{y})--({x(ci[1]):.5f},{y});',
                      rf'\fill[{color}] ({x(value):.5f},{y}) circle (2pt);'])
        for edge in ci:
            lines.append(rf'\draw[{color}] ({x(edge):.5f},{y-.1})--({x(edge):.5f},{y+.1});')
    for tick in [-.02,0,.02,.04,.06]:
        lines.append(rf'\draw ({x(tick):.5f},.7)--({x(tick):.5f},.61) node[below] {{{tick:.2f}}};')
    lines.append(r'\node at (5.1,.05) {Mean DCG difference (paired 95\% interval)};')
    return '\n'.join(lines+[r'\end{tikzpicture}'])


def coverage_figure():
    lines = [r'\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize]']
    for i, (label, hits) in enumerate([('Description',336),('Frozen selector',329),('Fixed RRF',342),('Candidate union',383)]):
        y=3.6-i*.85
        color='navy' if i<3 else 'grayplot'
        end=2.8+5.4*hits/500
        lines.extend([rf'\node[anchor=east] at (2.65,{y+.2}) {{{label}}};',
                      rf'\fill[lightplot] (2.8,{y}) rectangle (8.2,{y+.4});',
                      rf'\fill[{color}] (2.8,{y}) rectangle ({end:.5f},{y+.4});',
                      rf'\node[anchor=west] at ({end:.5f},{y+.2}) {{{hits}}};'])
    for tick in range(0,501,100):
        lines.append(rf'\node at ({2.8+5.4*tick/500:.5f},.6) {{{tick}}};')
    lines.append(r'\node at (5.2,.15) {Queries with target in top 1,000 ($n=500$)};')
    return '\n'.join(lines+[r'\end{tikzpicture}'])


preamble = r'''% Self-contained source: no external figures or bibliography files required.
% Compile with pdfLaTeX (twice), XeLaTeX, or Tectonic.
% IEEEtran conference class; identical report prose and table data to the Word draft.
\documentclass[conference,letterpaper]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,booktabs,tabularx,array,graphicx}
\usepackage{tikz,xcolor,balance}
\usepackage{url}
\usepackage[hidelinks,breaklinks]{hyperref}
\urlstyle{same}
\hypersetup{pdftitle={QPP-Based Query Variant Selection for Tip-of-the-Tongue Retrieval},pdfauthor={Jainil Patel}}
\definecolor{navy}{HTML}{173F63}
\definecolor{tealplot}{HTML}{13776D}
\definecolor{grayplot}{HTML}{727A83}
\definecolor{lightplot}{HTML}{EAECEF}
\emergencystretch=1em
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\makeatletter
\def\ps@draftreport{\def\@oddhead{}\def\@evenhead{}\def\@oddfoot{\hfil\footnotesize Draft - \thepage\hfil}\let\@evenfoot\@oddfoot}
\makeatother
\pagestyle{draftreport}
\title{QPP-Based Query Variant Selection for\\Tip-of-the-Tongue Retrieval}
\author{\IEEEauthorblockN{Jainil Patel}
\IEEEauthorblockA{Dhirubhai Ambani University\\IT550 Information Retrieval, Prof. Sandip Modha\\Working draft - 3 December 2026}}
\begin{document}
\maketitle
\thispagestyle{draftreport}
'''
parts=[preamble]
caption=None
table_count=figure_count=equation_count=0
preserved=[]
in_bibliography=False
for index, element in enumerate(doc.element.body):
    if element.tag.endswith('}tbl'):
        table_count+=1
        table=Table(element,doc)
        parts.append(table_tex(table,caption,table_count))
        preserved.extend(c.text for row in table.rows for c in row.cells)
        continue
    if not element.tag.endswith('}p'):
        continue
    p=Paragraph(element,doc)
    text=p.text
    if index<5:
        continue
    if element.find('.//m:oMath',NS) is not None:
        equation_count+=1
        parts.append(r'\[\mathrm{DCG}=\frac{1}{\log_2(r+1)},\qquad\mathrm{RR}=\frac{1}{r}.\]' if equation_count==1 else
                     r'\[\mathrm{RRF}(d)=\sum_v\frac{1}{60+\operatorname{rank}_v(d)}.\]')
        continue
    if not text.strip():
        continue
    if text.startswith('TABLE '):
        caption=text.split('\n',1)[1]
        continue
    preserved.append(text)
    if text.startswith('Abstract\u2014'):
        parts.extend([r'\begin{abstract}',escape(text.split('\u2014',1)[1]),r'\end{abstract}'])
    elif text.startswith('Index Terms\u2014'):
        parts.extend([r'\begin{IEEEkeywords}',escape(text.split('\u2014',1)[1]),r'\end{IEEEkeywords}'])
    elif p.style.name=='Heading 1':
        if text=='References':
            parts.extend([r'\balance',r'\begin{thebibliography}{10}',r'\raggedright'])
            in_bibliography=True
        else:
            if in_bibliography:
                parts.append(r'\end{thebibliography}')
                in_bibliography=False
            title=re.sub(r'^[IVX]+\. ','',text)
            command='section*' if text=='Reproducibility Note' else 'section'
            parts.append('\\'+command+'{'+escape(title)+'}')
    elif p.style.name=='Heading 2':
        parts.append(r'\subsection{'+escape(re.sub(r'^[A-Z]\. ','',text))+'}')
    elif text.startswith('Fig. '):
        figure_count+=1
        plot=difference_figure() if figure_count==1 else coverage_figure()
        parts.extend([r'\begin{figure}[!t]',r'\centering',r'\resizebox{\columnwidth}{!}{%',plot,'}',
                      r'\caption{'+escape(re.sub(r'^Fig\. \d+\. ','',text))+'}',
                      r'\label{fig:'+str(figure_count)+'}',r'\end{figure}'])
    elif in_bibliography:
        match=re.match(r'\[(\d+)\] (.*)',text)
        parts.append(r'\bibitem{ref'+match[1]+'} '+escape(match[2],citations=False))
    else:
        parts.append(escape(text))
if in_bibliography:
    parts.append(r'\end{thebibliography}')
parts.append(r'\end{document}')
tex='\n\n'.join(parts)+'\n'
assert table_count==5 and figure_count==2 and equation_count==2
assert len(re.findall(r'\\bibitem',tex))==10
assert not any(ord(c)>127 for c in tex), sorted(set(c for c in tex if ord(c)>127))
(OUT/'IR_Project_Report.tex').write_text(tex,encoding='utf-8',newline='\n')
evidence={'source_docx_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          'latex_sha256':hashlib.sha256(tex.encode()).hexdigest(),
          'preserved_blocks_and_cells':len(preserved),'tables':table_count,'figures':figure_count,
          'equations':equation_count,'references':10,
          'content_policy':'All body prose, references, table cells and captions copied from the checked Word draft; native LaTeX section numbering, citations, equations and vector figures.'}
(OUT/'conversion_verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
print(json.dumps(evidence,indent=2))
