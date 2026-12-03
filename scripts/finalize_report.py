"""Build the final, self-contained IEEE LaTeX manuscript and native diagram.

The previous checked draft remains an archived source. Queued experiments
are excluded; completed fusion-pilot findings retain their exploratory label.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/report/final'
OUT.mkdir(exist_ok=True)
source=ROOT/'docs/report/latex/IR_Project_Report.tex'
tex=source.read_text(encoding='utf-8')

diagram=r'''
\begin{tikzpicture}[x=1cm,y=1cm,
 font=\fontsize{9}{10.5}\selectfont\rmfamily,
 box/.style={draw=navy,line width=.65pt,rounded corners=2pt,fill=navy!4,
              align=center,inner sep=5pt},
 flow/.style={->,>=stealth,line width=.75pt,draw=navy},
 train/.style={flow,dashed},
 note/.style={align=center,font=\fontsize{8}{9.5}\selectfont\rmfamily}]
\path[use as bounding box] (0,0) rectangle (20,12);
\node[box,text width=2.9cm,minimum height=1cm] (query) at (1.8,10.5)
 {\textbf{1. Input query}\\Tip-of-the-tongue description};
\node[box,text width=4cm,minimum height=1cm] (rewrite) at (6.5,10.5)
 {\textbf{2. Query reformulation}\\Rules + Qwen2.5-3B};
\node[box,text width=4cm,minimum height=1.7cm] (variants) at (6.5,8.2)
 {\textbf{Three query variants}\\Rule keywords\\Normalized LLM keywords\\Concise LLM description};
\node[box,text width=3.7cm,minimum height=1.1cm] (bm25) at (12,8.2)
 {\textbf{3. Lexical retrieval}\\BM25: $k_1=0.9$, $b=0.4$};
\node[box,text width=3.7cm,minimum height=1.1cm] (index) at (17,10.5)
 {\textbf{Wikipedia corpus}\\6,407,814 pages\\Shared Lucene index};
\node[box,text width=3.7cm,minimum height=1.1cm] (lists) at (17,8.2)
 {\textbf{Retrieved candidates}\\Three ranked lists\\Top 1,000 per variant};
\node[box,text width=4.2cm,minimum height=1.25cm] (selector) at (5.5,5.2)
 {\textbf{4a. Variant selection}\\Post-retrieval QPP\\or fitted ridge selector};
\node[box,text width=3.7cm,minimum height=1.25cm] (rrf) at (12.5,5.2)
 {\textbf{4b. Rank fusion}\\Equal-weight RRF, $k=60$\\Merge all three lists};
\node[box,text width=3.1cm,minimum height=1.25cm,fill=gray!5] (training) at (1.9,2)
 {\textbf{Offline training}\\500 training queries\\Qrels $\rightarrow$ ridge weights};
\node[box,text width=3.2cm,minimum height=1.1cm] (selected) at (6.2,2)
 {\textbf{Selected ranking}\\One existing list\\DCG, RR, S@$k$};
\node[box,text width=4.6cm,minimum height=2cm,fill=tealplot!7] (ce) at (12.5,2)
 {\textbf{5. Optional semantic stage}\\MiniLM scores RRF top 100\\CE reranking or CE--RRF blend\\Keep ranks 101--1,000};
\node[box,text width=3.2cm,minimum height=1.25cm] (output) at (17.8,2)
 {\textbf{6. Final ranking}\\Top 1,000 pages\\DCG, RR, S@$k$};
\draw[flow] (query.east)--(rewrite.west);
\draw[flow] (rewrite.south)--(variants.north);
\draw[flow] (variants.east)--node[above,note]{Three\\searches}(bm25.west);
\draw[flow] (index.south)--(17,9.4)--(12,9.4)--(bm25.north);
\draw[flow] (bm25.east)--(lists.west);
\draw[flow] (lists.south)--(17,6.5)--(5.5,6.5)--(selector.north);
\draw[flow] (12.5,6.5)--(rrf.north);
\fill[navy] (12.5,6.5) circle (1.2pt);
\draw[train] (training.north)--(1.9,5.2)--(selector.west);
\draw[flow] (selector.south)--(5.5,3.5)--(6.2,3.5)--(selected.north);
\draw[flow] (rrf.south)--(ce.north);
\draw[flow] (rrf.east)--node[above,note]{RRF baseline}(17.8,5.2)--(output.north);
\draw[flow] (ce.east)--(output.west);
\node[note,text width=20cm] at (10,.15)
 {Selection and fusion are alternative experimental paths. Dashed arrows denote offline training.\\
 Relevance labels are excluded from inference; evaluation uses labels only after rankings are fixed.};
\end{tikzpicture}
'''

# Author block and clean publication-style front matter.
tex=re.sub(r'\\makeatletter\n\\def\\ps@draftreport.*?\\pagestyle\{draftreport\}',
           r'\\pagestyle{plain}',tex,flags=re.S)
tex=tex.replace(r'\thispagestyle{draftreport}',r'\thispagestyle{plain}')
tex=tex.replace(r'\maketitle',r'\maketitle'+'\n'+r'\raggedbottom')
tex=tex.replace(r'\IEEEauthorblockN{Jainil Patel}',r'\IEEEauthorblockN{Jainil Patel (202301205)}')
tex=tex.replace(r'\\Working draft - 3 December 2026',
                r'\\\href{https://github.com/Jainil-Patel1210/tot-qpp}{github.com/Jainil-Patel1210/tot-qpp}')
tex=tex.replace('% IEEEtran conference class; identical report prose and table data to the Word draft.',
                '% Final course-project report. All figures are drawn natively in LaTeX.')
tex=re.sub(r' The pinned model revision is \\texttt\{[a-f0-9]+\}\.', '',tex)
tex=tex.replace(r'\section{Limitations and Ongoing Work}',r'\section{Limitations}')
tex=tex.replace('Notebook 21 scores', 'The semantic reranking experiment scores')
tex=tex.replace('publisher-pinned MS MARCO','pretrained MS MARCO')
# Keep actual papers only; dataset/model details remain in prose, repo is above.
for key in ['ref1','ref7','ref9','ref10']:
    tex=tex.replace(' '+r'\cite{'+key+'}', '')
    tex=re.sub(r'\\bibitem\{'+key+r'\}[^\n]*\n', '',tex)
tex=tex.replace('The public repository is available in.', 'Code and compact results are available through the repository linked above.')
tex=tex.replace('The public repository is available in .', 'Code and compact results are available through the repository linked above.')
tex=re.sub(r'\\section\*\{Reproducibility Note\}.*?\\end\{document\}',r'\\end{document}',tex,flags=re.S)
tex=tex.replace('Unused qids 1001--1500 remain reserved for confirmation of any newly chosen recipe.',
                'No additional confirmation results are included in this report.')
tex=tex.replace('Reserved: 1001--1500 & 500 & Future confirmation; not evaluated \\\\\n','')

# Native full-width architecture is first in the figure sequence.
arch=r'''
\begin{figure*}[!t]
\centering
\resizebox{\textwidth}{!}{%'''+diagram+r'''}
\caption{System architecture. All first-stage candidate lists use the same BM25 index with different query variants. Post-retrieval QPP/ridge selection and RRF fusion are compared as alternatives; pre-retrieval QPP is evaluated separately as a one-search baseline. The optional semantic stage scores the fused top 100 using the concise LLM description and stored page text; its remaining ranks stay unchanged.}
\label{fig:architecture}
\end{figure*}
'''
tex=tex.replace(r'\section{Query Variants and Selection Methods}',
                r'\section{Query Variants and Selection Methods}'+'\n\n'+arch+
                '\nThe architecture is shown in Fig.~\\ref{fig:architecture}. The optional semantic stage includes the completed reranking and exploratory score-fusion experiments.\n')

# Completed saved-score experiments are included; queued confirmation is excluded.
pilot=json.loads((ROOT/'results/fusion-pilot/metrics.json').read_text())
names=[('Fixed RRF','rrf_k60'),('CE replacement','cross_encoder_replace'),
       ('Equal rank fusion','rrf_ce_rank_fusion_k60'),('Score blend: CE 0.25','rrf_ce_minmax_alpha025'),
       ('Score blend: CE 0.50','rrf_ce_minmax_alpha050'),('Score blend: CE 0.75','rrf_ce_minmax_alpha075')]
rows=[]
for label,key in names:
    m=pilot['metrics'][key]
    rows.append(label+' & '+f"{m['DCG']:.4f} & {m['S@1']:.3f} & {m['S@10']:.3f} & {m['S@1000']:.3f}"+r' \\')
section=r'''
\subsection{Exploratory fusion of lexical and semantic evidence}
Rather than replacing the RRF order with cross-encoder scores, we combine the two signals on the same top-100 pool. One method applies equal-weight RRF with $k=60$ to the original and cross-encoder orderings. Another minmax-normalizes the original RRF scores and cross-encoder logits separately within each query, then computes
\[
s(d)=(1-\alpha)\widehat{s}_{\mathrm{RRF}}(d)+\alpha\widehat{s}_{\mathrm{CE}}(d).
\]
We test $\alpha\in\{0.25,0.50,0.75\}$; a constant score vector maps to zero. Ties retain the original RRF position, and ranks 101--1000 remain unchanged. These experiments reuse saved lists/logits and require no new retrieval or model inference.
\begin{table}[!t]
\caption{Exploratory saved-score fusion on batch 01}
\label{tab:fusionpilot}
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\columnwidth}{@{}Yrrrr@{}}
\toprule
\textbf{Method} & \textbf{DCG} & \textbf{S@1} & \textbf{S@10} & \textbf{S@1000} \\
\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule
\end{tabularx}
\end{table}
The strongest explored blend uses $\alpha=0.75$, reaching DCG 0.313497 versus RRF 0.263830. Its paired difference is +0.049667, with unadjusted 95\% interval [0.030192, 0.069155], and 130 query wins, 66 losses and 304 ties. Success@1 rises from 0.120 to 0.178 and Success@10 from 0.292 to 0.368; Success@1000 remains 0.684. Equal-weight rank fusion reaches DCG 0.309503, paired gain +0.045674, interval [0.029540, 0.061574]. These results suggest complementary ranking evidence, but the methods and blend weight were compared on an already examined batch. The intervals do not independently confirm the selected winner, and no fresh-query confirmation result is claimed.

The full 11-configuration screen also tests RRF constants 20/60/100 and a tail that retains the top 200 before adding unseen pages round-robin from the three original lists. Changing the constant does not improve DCG here. With $k=60$, the tail recovers two targets but displaces eight, reducing Success@1000 to 0.672. Protecting a prefix therefore does not guarantee greater total coverage. All outcomes are retained, including these losses.

'''
tex=tex.replace(r'\subsection{Compute and reproducibility}',section+r'\subsection{Compute and reproducibility}')
tex=tex.replace('A fixed cross-encoder reranker gives a higher point DCG of 0.2704, but its additional gain over fusion is uncertain.',
 'A fixed cross-encoder reranker reaches DCG 0.2704 with an uncertain incremental gain. Exploratory fusion of its scores with RRF reaches 0.3135, requiring independent confirmation after method selection.')
tex=tex.replace('Semantic reranking yields the highest point DCG on that batch, but its additional gain over RRF is uncertain and requires extra inference.',
 'Cross-encoder replacement has an uncertain incremental gain. Combining its scores with RRF produces a stronger exploratory point result, but the selected blend has not been independently confirmed.')
tex=tex.replace('The mixed outcomes and added inference cost favor retaining RRF as the simpler reference system.',
 'The mixed replacement outcomes motivate the score-fusion experiment described next, while RRF remains the simpler reference system.')
tex=tex.replace('Its uncertain incremental gain motivates controlled work on document evidence and model transfer, rather than assuming a semantic model must improve retrieval.',
 'The replacement result is uncertain, while the stronger score-fusion result follows a method/weight search on the examined batch. Neither establishes generalization for a newly selected recipe.')
tex=tex.replace(r'\begin{thebibliography}{10}',r'\begin{thebibliography}{6}')
assert len(re.findall(r'\\bibitem',tex))==6
assert not re.search(r'\bNotebook 24\b|Working draft|Draft -|aa8e725|1001--1500',tex)
assert not re.search(r'\\texttt\{[a-f0-9]{40}',tex)
(OUT/'IR_Project_Report.tex').write_text(tex,encoding='utf-8',newline='\n')
standalone=r'''\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\renewcommand{\rmdefault}{ptm}
\usepackage{tikz,xcolor}
\definecolor{navy}{HTML}{173F63}
\definecolor{tealplot}{HTML}{13776D}
\paperwidth=21cm \paperheight=13cm
\textwidth=20cm \textheight=12cm
\oddsidemargin=\dimexpr .5cm-1in\relax
\topmargin=\dimexpr .5cm-1in\relax
\headheight=0pt \headsep=0pt \footskip=0pt
\pagestyle{empty}
\setlength{\parindent}{0pt}
\special{papersize=21cm,13cm}
\begin{document}
\noindent
'''+diagram+r'\end{document}'+'\n'
(OUT/'Architecture_Diagram.tex').write_text(standalone,encoding='utf-8',newline='\n')
evidence={'author':'Jainil Patel (202301205)','date_shown':False,'references':'six main research papers only',
          'notebook24_included':False,'completed_fusion_pilot_included':'exploratory; no independent confirmation claimed',
          'report_sha256':hashlib.sha256(tex.encode()).hexdigest(),
          'architecture_source_sha256':hashlib.sha256(standalone.encode()).hexdigest(),
          'fusion_metrics_sha256':hashlib.sha256((ROOT/'results/fusion-pilot/metrics.json').read_bytes()).hexdigest()}
(OUT/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8',newline='\n')
print('Built final manuscript and standalone native TikZ diagram:',OUT)
