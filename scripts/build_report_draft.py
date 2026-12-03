"""Build an IEEE-style Word draft and figures from verified project artifacts.

Use the bundled document runtime. Export this DOCX with Word, then visually
inspect every PDF page before delivery. Pending experiments are not results.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing, Line, Circle, Rect, String
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/report'
FIG = OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(exist_ok=True)
EVIDENCE = {}


def read(relative):
    path = ROOT / relative
    EVIDENCE[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8'))


dev = read('results/variants/llm-rule-dev-comparison.json')
ridge = read('results/variants/targeted-supervised-dev-metrics.json')
held = read('results/heldout/heldout-batch-01-frozen-selector-metrics.json')
fusion = read('results/heldout/heldout-batch-01-rrf-metrics.json')
pre = read('results/variants/pre-qpp-dev-metrics.json')
post = read('results/variants/targeted-score-qpp-dev-metrics.json')
rule_post = read('results/variants/score-qpp-dev-metrics.json')
rule_supervised = read('results/variants/supervised-rule-dev-metrics.json')
nested = read('results/train/nested-cv-batch-00-metrics.json')
pilot = read('results/train/model-size-pilot-retrieval-metrics.json')
textpilot = read('results/train/text-only-selector-train-cv-metrics.json')
rm3 = read('results/baselines/rm3-dev-metrics.json')
audit = read('results/variants/dev-headroom-audit.json')
rerank = read('results/heldout/rrf-reranker-metrics.json')
rerank_check = read('results/heldout/rrf-reranker-ingestion-validation.json')
assert rerank_check['passed'] and rerank['qids'] == 500
assert held['heldout_qids'] == fusion['qids'] == 500
assert held['model_weights_sha256'] == hashlib.sha256(
    (ROOT / 'results/models/targeted-ridge-weights.json').read_bytes()).hexdigest()
assert fusion['k'] == 60


def export_plot(drawing, stem):
    pdf = FIG / (stem + '.pdf')
    renderPDF.drawToFile(drawing, str(pdf))
    runtime = Path(sys.executable).parent.parent
    poppler = runtime / 'native/poppler/Library/bin/pdftoppm.exe'
    assert poppler.is_file(), 'Run with the resolved bundled Python runtime'
    subprocess.run([str(poppler), '-png', '-singlefile', '-r', '300', str(pdf), str(FIG / stem)],
                   check=True, capture_output=True)
    return FIG / (stem + '.png')


def difference_plot():
    d = Drawing(252, 169)
    left, right, bottom, top = 108, 242, 30, 154
    low, high = -.02, .07
    x = lambda value: left + (value-low)/(high-low)*(right-left)
    d.add(Line(x(0), bottom, x(0), top, strokeColor=colors.HexColor('#777777'),
               strokeDashArray=[2, 2], strokeWidth=.6))
    items = [
        ('Dev: selector - desc.', ridge['dev_paired_vs_fixed_description']['mean_DCG_difference'],
         ridge['dev_paired_vs_fixed_description']['bootstrap_95_percentile']),
        ('New: selector - desc.', held['paired_vs_fixed_description']['mean_DCG_difference'],
         held['paired_vs_fixed_description']['bootstrap_95_percentile']),
        ('New: RRF - selector', fusion['paired_comparisons']['fixed_rrf_vs_frozen_selector']['DCG']['mean_difference'],
         fusion['paired_comparisons']['fixed_rrf_vs_frozen_selector']['DCG']['paired_bootstrap_95pct_CI']),
        ('New: RRF - desc.', fusion['paired_comparisons']['fixed_rrf_vs_fixed_description']['DCG']['mean_difference'],
         fusion['paired_comparisons']['fixed_rrf_vs_fixed_description']['DCG']['paired_bootstrap_95pct_CI']),
    ]
    for i, (label, value, ci) in enumerate(items):
        y = top - 15 - i*29
        color = colors.HexColor('#173F63') if i < 2 else colors.HexColor('#13776D')
        d.add(String(left-6, y-2.5, label, textAnchor='end', fontName='Times-Roman', fontSize=7.7))
        d.add(Line(x(ci[0]), y, x(ci[1]), y, strokeColor=color, strokeWidth=1.1))
        for edge in ci:
            d.add(Line(x(edge), y-3, x(edge), y+3, strokeColor=color, strokeWidth=.8))
        d.add(Circle(x(value), y, 2.3, fillColor=color, strokeColor=color))
    d.add(Line(left, bottom, right, bottom, strokeWidth=.6))
    for tick in [-.02, 0, .02, .04, .06]:
        d.add(Line(x(tick), bottom, x(tick), bottom-3, strokeWidth=.6))
        d.add(String(x(tick), bottom-12, f'{tick:.2f}', textAnchor='middle', fontName='Times-Roman', fontSize=7.5))
    d.add(String((left+right)/2, 3, 'Mean DCG difference (paired 95% interval)', textAnchor='middle',
                 fontName='Times-Roman', fontSize=8))
    return export_plot(d, 'paired_dcg_differences')


def coverage_plot():
    d = Drawing(252, 143)
    left, width = 83, 157
    labels = [('Description', 336), ('Frozen selector', 329), ('Fixed RRF', 342), ('Candidate union', 383)]
    for i, (label, hits) in enumerate(labels):
        y = 114-i*25
        d.add(String(left-5, y+3, label, textAnchor='end', fontName='Times-Roman', fontSize=8))
        d.add(Rect(left, y, width, 13, fillColor=colors.HexColor('#EAECEF'), strokeColor=None))
        d.add(Rect(left, y, width*hits/500, 13, fillColor=colors.HexColor('#173F63') if i<3 else colors.HexColor('#727A83'), strokeColor=None))
        d.add(String(left+width*hits/500+3, y+3, str(hits), fontName='Times-Roman', fontSize=8))
    for tick in [0, 100, 200, 300, 400, 500]:
        d.add(String(left+width*tick/500, 14, str(tick), textAnchor='middle', fontName='Times-Roman', fontSize=7.5))
    d.add(String(left+width/2, 1, 'Queries with target in top 1,000 (n = 500)', textAnchor='middle',
                 fontName='Times-Roman', fontSize=8))
    return export_plot(d, 'heldout_candidate_coverage')


plot1, plot2 = difference_plot(), coverage_plot()
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(.625)
sec.top_margin, sec.bottom_margin = Inches(.75), Inches(.75)
sec.header_distance = sec.footer_distance = Inches(.3)
for style in doc.styles:
    if style.type == 1:
        style.font.name = 'Times New Roman'
        fonts = style.element.get_or_add_rPr().find(qn('w:rFonts'))
        if fonts is not None:
            for key in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme']:
                fonts.attrib.pop(qn('w:'+key), None)
            fonts.set(qn('w:ascii'), 'Times New Roman')
            fonts.set(qn('w:hAnsi'), 'Times New Roman')
normal = doc.styles['Normal']
normal.font.size = Pt(10)
normal.paragraph_format.line_spacing = 1
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.first_line_indent = Inches(.14)
normal.paragraph_format.widow_control = True
for name in ['Heading 1', 'Heading 2']:
    st = doc.styles[name]
    st.font.size = Pt(10)
    st.font.bold = False
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.first_line_indent = Inches(0)
    st.paragraph_format.space_before = Pt(7)
    st.paragraph_format.space_after = Pt(3)
    st.paragraph_format.keep_with_next = True
doc.styles['Heading 1'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.styles['Heading 1'].font.small_caps = True
doc.styles['Heading 2'].font.italic = True
doc.core_properties.title = 'QPP-Based Query Variant Selection for Tip-of-the-Tongue Retrieval'
doc.core_properties.author = 'Jainil Patel'
doc.core_properties.subject = 'IT550 project report draft, verified results through 3 December 2026'
doc.core_properties.keywords = 'information retrieval, ToT, QPP, query rewriting, reciprocal rank fusion'


def para(text, *, size=None, bold=False, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    follows_table = len(doc._element.body) >= 2 and doc._element.body[-2].tag == qn('w:tbl')
    p = doc.add_paragraph()
    p.alignment = align
    if not indent:
        p.paragraph_format.first_line_indent = Inches(0)
    if follows_table:
        p.paragraph_format.space_before = Pt(3)
    r = p.add_run(text)
    r.bold = bold
    if size:
        r.font.size = Pt(size)
    return p


def heading(text, level=1):
    return doc.add_paragraph(text, style='Heading '+str(level))


def table(caption, headers, data, widths):
    numeric = {i for i in range(len(headers)) if all(re.fullmatch(r'[+\-\d.]+', str(row[i])) for row in data)}
    p = para(caption, size=8, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(headers))
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Inches(w)
    for i, label in enumerate(headers):
        t.rows[0].cells[i].text = label
    repeat = OxmlElement('w:tblHeader')
    t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row in data:
        for c, value in zip(t.add_row().cells, row):
            c.text = str(value)
    for rowid, row in enumerate(t.rows):
        no_split = OxmlElement('w:cantSplit')
        row._tr.get_or_add_trPr().append(no_split)
        for i, (cell, width) in enumerate(zip(row.cells, widths)):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for edge in ['top', 'bottom', 'left', 'right']:
                e = OxmlElement('w:'+edge);e.set(qn('w:w'), '35');e.set(qn('w:type'), 'dxa');margins.append(e)
            tcpr.append(margins)
            borders = OxmlElement('w:tcBorders')
            for edge in ['top', 'bottom', 'left', 'right']:
                e = OxmlElement('w:'+edge)
                line = (rowid==0 and edge in ['top', 'bottom']) or (rowid==len(t.rows)-1 and edge=='bottom')
                e.set(qn('w:val'), 'single' if line else 'nil');e.set(qn('w:sz'), '5');e.set(qn('w:color'), '666666');borders.append(e)
            tcpr.append(borders)
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Inches(0)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1
                p.paragraph_format.keep_with_next = rowid < len(t.rows)-1
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i in numeric else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(8 if rowid==0 else 8.5);r.bold = rowid==0
    return t


def figure(path, caption):
    p = doc.add_paragraph();p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = Pt(5);p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(3.45))
    p = para(caption, size=8, indent=False)
    p.paragraph_format.space_after = Pt(5)


def mtext(text):
    r = OxmlElement('m:r');t = OxmlElement('m:t');t.text = text;r.append(t);return r


def frac(numerator, denominator):
    f = OxmlElement('m:f')
    for tag, text in [('num', numerator), ('den', denominator)]:
        part = OxmlElement('m:'+tag);part.append(mtext(text));f.append(part)
    return f


def equation(prefix, numerator, denominator, suffix=''):
    p = doc.add_paragraph();p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    om = OxmlElement('m:oMath')
    om.append(mtext(prefix));om.append(frac(numerator, denominator))
    if suffix:om.append(mtext(suffix))
    p._p.append(om)


para('QPP-Based Query Variant Selection for\nTip-of-the-Tongue Retrieval', size=24, indent=False,
     align=WD_ALIGN_PARAGRAPH.CENTER)
para('Jainil Patel', size=11, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
para('Dhirubhai Ambani University\nIT550 Information Retrieval, Prof. Sandip Modha', size=10,
     indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
para('Working draft - 3 December 2026', size=9, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
cols = sec2._sectPr.find(qn('w:cols'))
cols.set(qn('w:num'), '2');cols.set(qn('w:space'), '360')
footer = sec2.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.paragraph_format.first_line_indent = Inches(0)
r = footer.add_run('Draft - ');r.font.size = Pt(8)
field = OxmlElement('w:fldSimple');field.set(qn('w:instr'), 'PAGE');footer._p.append(field)

para('Abstract—Tip-of-the-tongue retrieval identifies an item from a verbose description that omits its name. '
     'This project evaluates query rewriting, query performance prediction (QPP), supervised variant selection, '
     'and rank fusion on the English NTCIR-19 collection of 6.4 million Wikipedia pages. On 500 development queries, '
     'a fixed Qwen2.5-3B concise rewrite raises BM25 mean discounted cumulative gain (DCG) from 0.0728 to 0.2882. '
     'The tested unsupervised predictors do not surpass the strongest fixed rewrite in their respective candidate sets. '
     'A ridge selector trained on 500 separate training queries achieves development DCG 0.3008, but its paired gain '
     'is uncertain. With weights frozen, it reaches DCG 0.2398 on another 500 training queries, versus 0.2249 for the '
     'predeclared description baseline; the 95% paired bootstrap interval for the gain is [0.0019, 0.0284]. '
     'A predeclared reciprocal rank fusion baseline reaches 0.2638 and outperforms the selector on this batch. '
     'A fixed cross-encoder reranker gives a higher point DCG of 0.2704, but its additional gain over fusion is uncertain. '
     'The results support rewriting and, under the reported scope, fusion, while qualifying the gains and cost of selection.',
     size=9, bold=True, indent=False)
para('Index Terms—information retrieval, tip-of-the-tongue retrieval, query reformulation, query performance prediction, rank fusion.',
     size=9, bold=True, indent=False)

heading('I. Introduction')
para('A user may remember a film scene, a book plot, a machine, or a place without recalling its name. '
     'The resulting query often mixes useful clues with conversational framing, uncertain dates, exclusions and irrelevant memories. '
     'A lexical retriever must connect that description to the correct item even when the query lacks an exact title. '
     'The NTCIR-19 tip-of-the-tongue (ToT) task makes this a known-item search problem: return a ranked list of Wikipedia page identifiers for one target [1].')
para('Rewriting offers several plausible search queries for the same information need. A keyword list may preserve distinctive terms, '
     'whereas a concise sentence may preserve relationships. Neither form must be best for every query. This motivates QPP: '
     'estimate the usefulness of a candidate without knowing the target, then choose a candidate for retrieval. '
     'Arabzadeh et al. study this within-query selection problem in retrieval and retrieval-augmented generation [2]. '
     'The present project evaluates its transfer to English ToT retrieval, with a separate supervised selector and a fusion comparison.')
para('The distinction between selecting a query before retrieval and selecting after seeing retrieved scores is central. '
     'A pre-retrieval method may require only one search. Our main learned selector uses score features from all three candidate lists, '
     'so it pays for three searches before choosing. Once those lists exist, combining their ranks is a relevant comparator. '
     'A gain over the original verbose query alone would not establish that selection adds value beyond a strong fixed rewrite.')
para('Four research questions organize the experiments. RQ1 asks whether rewriting improves retrieval and how much oracle headroom remains. '
     'RQ2 asks whether the tested unsupervised QPP methods beat fixed variant types. RQ3 asks whether supervised selection improves on a '
     'strong fixed baseline and generalizes to unused queries. RQ4 compares selecting one ranking with fixed reciprocal rank fusion. '
     'Language transfer is outside the completed experimental scope.')

heading('II. Related Work')
para('Arabzadeh et al. evaluate discrimination among variants of the same information need, rather than only predicting difficulty across '
     'unrelated queries. Their study distinguishes retrieval and generation objectives and reports competitive inexpensive pre-retrieval '
     'predictors [2]. We adopt the decision-based comparison with fixed variants and a relevance oracle. We do not reproduce every predictor, '
     'retriever or generation setting in that work; the present conclusions apply to the implemented ToT configurations.')
para('Mukhopadhyay, Ghosh and Chatterjee examine LLM reformulation followed by multistage retrieval and reranking for TREC 2025 ToT [3]. '
     'Sotic and Kamps examine hedge removal, negation and query drift, and report that effects differ between simulated and human queries [4]. '
     'These studies motivate rewriting, careful treatment of pseudo-relevance feedback, and candidate-pool analysis. Their datasets and metric '
     'definitions differ from ours, so their scores are not numerical baselines for this project.')
para('BM25 provides a lexical foundation [5]. Pyserini supplies Lucene indexing and retrieval interfaces [6]. Qwen2.5 supplies the instruction '
     'model used to produce cached rewrites [7]. Reciprocal rank fusion (RRF) combines positions from multiple rankings without fitting '
     'relevance weights [8]. The contribution here is an empirical evaluation of these choices on the same ToT queries, including negative '
     'QPP findings, grouped validation and an independent frozen-selector comparison.')

heading('III. Data and Experimental Protocol')
heading('A. Corpus, query partitions and labels', 2)
para('The English collection contains 6,407,814 Wikipedia pages and 4,000 labeled training queries; the development set contains 500 labeled '
     'queries [1]. We built one Lucene index over title followed by body text in a single contents field, retaining raw text, positions and '
     'document vectors. The reusable private Kaggle index occupies approximately 26.49 GB. Each evaluated query has one positive target page. '
     'All retrieval runs retain up to 1,000 unique page identifiers.')
table('TABLE I\nQUERY PARTITIONS USED IN THIS PROJECT', ['Partition', 'Queries', 'Role'], [
    ['Train batch 00: 0001–0500', '500', 'Fit models; grouped CV'],
    ['Development: 4001–4500', '500', 'Rewriting and selector analysis'],
    ['Independent batch 01: 0501–1000', '500', 'Frozen selector; fixed RRF'],
    ['Model-size pilot: subset of batch 00', '100', 'Exploratory paired ablation'],
    ['Reserved: 1001–1500', '500', 'Future confirmation; not evaluated'],
], [1.55, .45, 1.45])
para('Only batch 00 supplies labels for the fitted selector. Its 500 queries produce 1,500 targeted candidate rows, but those rows are not '
     '1,500 independent information needs. Cross-validation therefore groups all variants of each query together. Batch 01 was generated '
     'and retrieved after the original ridge coefficients were committed and frozen. It is an independent holdout within the public training '
     'collection, not an official hidden test set. The numerically ordered partitions are not claimed to be random or equally difficult.')
heading('B. Baselines and retrieval settings', 2)
para('BM25 uses k1 = 0.9 and b = 0.4 throughout the comparisons. These values were held fixed, rather than tuned for this ToT corpus. '
     'The original-query baseline is compared with RM3 using ten feedback documents, ten expansion terms and original-query weight 0.5. '
     'RM3 treats highly ranked documents as provisional relevance evidence and expands the query; the experiment tests whether that '
     'feedback helps when the initial ToT ranking is weak. Rewriting and selection comparisons use the same index and retrieval depth.')
heading('C. Metrics and uncertainty', 2)
para('For a target at rank r within the top 1,000, the per-query metrics are defined below; both are zero if the target is absent. '
     'Reported DCG and RR are means over queries, so the RR column corresponds to mean reciprocal rank. Success@k is the fraction of '
     'queries whose target occurs at or above k. With one target per query, Success@1000 measures target coverage at the retained depth.')
equation('DCG = ', '1', 'log₂(r + 1)', '     RR = 1/r')
para('Uncertainty is estimated by resampling complete queries with replacement 10,000 times, using seed 42 and percentile 95% intervals. '
     'Differences are paired: the same sampled query contributes both systems\' outcomes. These intervals condition on the fitted models and '
     'candidate pool; they do not include variability from retraining on new datasets. The primary independent comparison is the frozen '
     'selector against fixed LLM description. Fusion and diagnostic comparisons are secondary, with unadjusted intervals. We report '
     'paired intervals and cutoff tradeoffs, without interpreting every observed gain as established.')

heading('IV. Query Variants and Selection Methods')
heading('A. Deterministic and LLM variants', 2)
para('Four deterministic variants are generated from query text alone: original, clean, keywords and salient sentences. Clean removes '
     'specified conversational phrases and hedges. Keywords selects up to 48 distinct content terms using frequency, length and digit cues, '
     'then restores their original order. Salient sentences selects up to three sentences using a clue-density heuristic. These procedures '
     'are fixed and applied identically across query partitions; they are not learned from target pages.')
para('Qwen2.5-3B-Instruct produces two further variants: a keyword rewrite requested to contain at most 35 words, and a concise factual '
     'description requested to contain at most 50 words. The system prompt asks for concrete positive clues, omission of exclusion-only names, '
     'and no unsupported facts or answers. Generation is greedy with a 96-token cap and float16 weights. The pinned model revision is '
     'aa8e72537993ba99e69dfaafa59ed015b17504d1. Outputs are cached once rather than regenerated for each retrieval method.')
para('The word limits are prompt instructions, not guarantees. Some keyword outputs join clues with underscores or hyphens. A label-free '
     'normalized copy splits those separators, extracts tokens, removes case-insensitive duplicates and retains at most 35 tokens. We '
     'preserve the raw strings for comparison. The focused candidate set for the main learned selector is rule keywords, normalized LLM '
     'keywords and LLM description. This retains most of the observed oracle headroom while avoiding searches for weaker types.')
heading('B. Unsupervised QPP', 2)
para('Pre-retrieval predictors use analyzed terms and index statistics: mean, maximum and sum IDF; average inverse collection-term '
     'frequency; average simplified collection query score (SCQ); and simplified clarity score (SCS). Our smoothed IDF is ln((N + 1)/(df + 1)). '
     'SCQ multiplies this IDF by one plus log collection frequency; SCS compares the query term distribution with the collection distribution. '
     'Out-of-vocabulary terms are excluded. Exact implementations and formulas are preserved in the project QPP protocol.')
para('Five post-retrieval predictors use the top 100 BM25 scores: their population standard deviation, that deviation divided by the '
     'absolute mean, the highest score, the top-ten mean and the normalized gap from rank one to rank ten. We name these operationally: '
     'our mean-normalized score spread is not claimed to reproduce every collection-normalized NQC formulation. Each method chooses the '
     'highest-scoring variant without seeing qrels. All predetermined methods are retained in the saved results; a descriptive best '
     'development score is not treated as an independently selected winner.')
heading('C. Supervised selector and validation', 2)
para('For each query/candidate pair, the main model uses 17 features: three type indicators, five retrieved-score features, two word-count '
     'features, and centered versions of those seven numeric features relative to the query\'s candidate mean. The target is the candidate\'s '
     'observed training DCG. A standardized ridge regressor, a shallow random forest and histogram gradient boosting are compared using '
     'five training-query folds. Mean held-out DCG chooses the strategy; the fixed-description baseline wins a tie. Ridge with alpha 10 '
     'wins this initial comparison and is refitted on all 500 training queries.')
para('The ridge\'s training cross-validation DCG is 0.4065, against 0.3940 for fixed description. A separate nested procedure uses five outer '
     'query folds and four inner folds to evaluate the full model-choice process. It reaches 0.3990 versus 0.3940, with a gain interval '
     'of [-0.0136, 0.0235]. This cautions against reading the initial model-choice score as definitive evidence. The original full-batch '
     'ridge is retained for the subsequent independent frozen test; it is not replaced by a model chosen after inspecting batch 01.')
para('At inference, the model standardizes the features and predicts a score for each candidate, then selects the largest. The stored '
     'artifact contains the 17 coefficients, intercept, feature order and scaler values. Predictions reconstructed from this JSON match '
     'the saved development predictions. Because five inputs depend on retrieved lists, this is post-retrieval selection and requires '
     'three searches per user query, despite returning only one candidate ranking.')
heading('D. Oracle and fixed fusion', 2)
para('The selection oracle uses qrels to choose the candidate with the highest true DCG for each query. It diagnoses headroom and is '
     'not deployable. Preferring description whenever it ties for best changes attribution counts but not oracle DCG. Fusion instead '
     'combines all three top-1,000 lists. We predeclared equal-weight RRF with k = 60 before reading batch-01 labels, using the standard '
     'rank-based form [8]. A document absent from a list contributes zero; ties in fused score use document identifier order.')
equation('RRF(d) = Σᵥ ', '1', '60 + rankᵥ(d)')
para('RRF requires the same three searches already paid for by the post-retrieval selector. It may exploit agreement and complementary '
     'candidates without a learned confidence model. Its output is again truncated to 1,000 pages. The selection oracle bounds choosing '
     'one existing ranking; it does not bound every possible reranking of their union.')

heading('V. Results')
heading('A. Rewriting and feedback on development queries', 2)
dev_rows = [('Original BM25', dev['fixed']['original']), ('BM25 + RM3', rm3),
            ('Rule keywords', dev['fixed']['keywords']), ('Raw LLM keywords', dev['fixed']['llm_keywords_raw']),
            ('Normalized LLM keywords', dev['fixed']['llm_keywords_normalized']),
            ('LLM description', dev['fixed']['llm_description']), ('Targeted ridge', ridge['dev_selected']),
            ('Three-candidate oracle', dev['targeted_oracle'])]
table('TABLE II\nDEVELOPMENT RESULTS (500 QUERIES)', ['Method', 'DCG', 'RR', 'S@10', 'S@1000'],
      [[name]+[f'{m[k]:.4f}' if k in ['DCG','RR'] else f'{m[k]:.3f}' for k in ['DCG','RR','S@10','S@1000']] for name,m in dev_rows],
      [1.45, .50, .50, .50, .50])
para('Fixed LLM description raises DCG from 0.0728 to 0.2882, approximately fourfold, while Success@1000 rises from 0.288 to 0.764. '
     'Rule keywords already reach 0.2170. Description exceeds rule keywords by 0.07125 mean DCG, with a paired interval '
     '[0.04733, 0.09519] and 254 query gains, 121 losses and 125 ties. This supports rewriting as the largest measured intervention '
     'in the development pipeline, while showing that individual losses remain.')
para('RM3 reduces DCG to 0.0338: it improves 19 queries, worsens 132 and ties 349. This is evidence against this feedback configuration '
     'on original ToT queries, not against every feedback strategy. Feedback drift is plausible, but rank changes alone do not establish '
     'its cause. The direction is consistent with related ToT observations [3], [4], without implying equal datasets or effect sizes.')
para('Raw LLM keywords return no documents for 31 queries, all with one underscored token. Normalization restores result lists and finds '
     'the target within 1,000 for 20 of those failures. Across all 500 queries its DCG gain over raw keywords is 0.01925, interval '
     '[0.01059, 0.02918]. This is an operational formatting result; it is not a manually judged hallucination rate.')
heading('B. QPP and development selection', 2)
table('TABLE III\nQPP RESULTS RELATIVE TO THEIR FIXED BASELINES', ['Method / candidate set', 'DCG', 'Fixed'], [
    ['Best pre-QPP: SCQ average / rule', f"{pre['methods']['scq_avg']['DCG']:.4f}", '0.2170'],
    ['Best score-only QPP / rule', f"{max(m['DCG'] for m in rule_post['methods'].values()):.4f}", '0.2170'],
    ['Supervised rule pilot / rule', f"{rule_supervised['dev_selected']['DCG']:.4f}", '0.2170'],
    ['Best score-only QPP / targeted', f"{post['methods']['nqc_mean_100']['DCG']:.4f}", '0.2882'],
    ['Supervised ridge / targeted', f"{ridge['dev_selected']['DCG']:.4f}", '0.2882'],
], [2.24, .60, .61])
para('None of the tested unsupervised predictors exceeds its strongest fixed rewrite. Average SCQ reaches 0.216915 versus fixed '
     'rule keywords at 0.216977, but chooses keywords on 497 of 500 queries. Thus its near-match mostly reflects choosing the dominant '
     'type, rather than consistently identifying useful exceptions. On the targeted candidate set, the best observed score-only method '
     'reaches 0.2849, below fixed description at 0.2882. The word best in Table III summarizes the tested development methods; it is '
     'not a new validation result.')
para('The targeted ridge reaches 0.3008. Its gain of 0.01260 over description has interval [-0.00442, 0.03009], with 77 gains, 77 losses '
     'and 346 ties. Development evidence alone therefore does not establish an improvement. Its higher Success@1 (0.164 versus 0.136) '
     'coexists with lower Success@1000 (0.740 versus 0.764). The gain captures about 12.5% of the observed description-to-oracle gap; '
     'joint resampling of numerator and denominator gives a wide interval of approximately [-4.9%, 27.2%].')
heading('C. Independent frozen evaluation and rank fusion', 2)
held_rows = [('Rule keywords', fusion['metrics']['fixed_keywords']),
             ('Normalized LLM keywords', fusion['metrics']['fixed_llm_keywords_normalized']),
             ('Fixed LLM description', held['fixed_description']), ('Frozen ridge selector', held['selected']),
             ('Fixed RRF', fusion['metrics']['fixed_rrf']),
             ('RRF + cross-encoder', rerank['metrics']['reranked']),
             ('Selection oracle', held['three_variant_oracle'])]
table('TABLE IV\nINDEPENDENT BATCH 01 (500 QUERIES)', ['Method', 'DCG', 'RR', 'S@10', 'S@1000'],
      [[name]+[f'{m[k]:.4f}' if k in ['DCG','RR'] else f'{m[k]:.3f}' for k in ['DCG','RR','S@10','S@1000']] for name,m in held_rows],
      [1.45, .50, .50, .50, .50])
para('With its weights unchanged, the selector reaches DCG 0.239844 versus fixed description 0.224934 on the 500 unused queries. '
     'The primary paired gain is +0.014910, interval [0.001903, 0.028416], with 75 wins, 66 losses and 359 ties. Unlike the earlier '
     'development interval, this interval excludes zero. It supports an improvement over the predeclared description baseline on this '
     'batch, while Success@1000 falls from 0.672 to 0.658, corresponding to seven fewer retrieved targets.')
para('Normalized LLM keywords is the highest-DCG fixed type observed on this batch, at 0.235186. The selector\'s smaller gain over that '
     'type is +0.004659, interval [-0.012091, 0.021773]. Consequently, the primary result must not be generalized to a claim that '
     'selection reliably beats every fixed type. The change in which fixed type is strongest also illustrates why absolute scores '
     'should be compared within a query partition.')
para('Fixed RRF reaches DCG 0.263830 and Success@10 0.292. Its secondary gain over the selector is +0.023985, interval '
     '[0.006791, 0.041129]; over fixed description it is +0.038896, interval [0.021775, 0.056282]. It also exceeds normalized LLM '
     'keywords by +0.028644, interval [0.012521, 0.044429]. These unadjusted secondary comparisons favor fusion on this batch. '
     'Fusion raises Success@10 by 34 queries relative to the selector, using the same three result lists.')
para('The cross-encoder row in Table IV is a subsequent exploratory extension on the already examined batch, '
     'not part of the original frozen-selector comparison. Its incremental uncertainty and cost are reported in Section VI-C.')
figure(plot1, 'Fig. 1. Paired DCG differences. New denotes independent batch 01. '
       'The selector-versus-description comparison is primary on that batch; RRF intervals are secondary and unadjusted.')
heading('D. Coverage, ties and error analysis', 2)
para('On development queries, an alternate targeted variant strictly beats description on 220 queries; description is tied for best '
     'or better on 280. All three candidates have identical DCG on 102. Giving ties to description leaves oracle DCG unchanged '
     'but avoids interpreting tie-driven selection counts as evidence of useful switching. Of 118 description misses at depth 1,000, '
     'the other candidates recover 41; all three miss 77.')
para('On independent batch 01, description finds 336 targets, the selector 329, RRF 342 and the candidate union 383. Thus the union '
     'recovers 47 description misses, while 117 common misses remain. RRF retains fewer targets than the full union because its output '
     'is truncated to 1,000. Candidate generation and ranking are distinct opportunities: a reranker restricted to these lists cannot '
     'recover a target absent from their union, whereas a target already present may still benefit from better ordering.')
figure(plot2, 'Fig. 2. Target coverage on independent batch 01. The union is a diagnostic pool, '
       'not a deployed ranking; its 383 targets are a coverage ceiling for these candidates.')
para('Large individual changes deserve inspection even when the mean improves. In development, the selector chooses a missing-target '
     'variant for queries 4137 and 4476 although description ranks the target first. Conversely, rule keywords for query 4420 move the '
     'target from description rank 750 to rank one. These observed ranks identify successes and losses, but do not by themselves establish '
     'false memories, hallucinations, or missing page vocabulary. Such causal explanations require page-level review.')

heading('VI. Additional Ablations and Cost')
heading('A. Larger model and precision pilot', 2)
para('A separate pilot uses a uniform seed-42 sample of 100 batch-00 training queries and the same description prompt under three '
     'conditions: Qwen3B float16, Qwen3B 8-bit and Qwen7B 8-bit. The 3B float16 texts and retrieval ranks exactly reproduce the earlier '
     'baseline for all 100 queries. A matched 8-bit comparison separates the model-size question from a precision check, although model '
     'size still bundles architectural and training differences.')
table('TABLE V\nMODEL/PRECISION PILOT (100 TRAIN QUERIES)', ['Condition', 'DCG', 'S@10', 'S@1000'], [
    [label, f"{pilot['metrics'][key]['DCG']:.4f}", f"{pilot['metrics'][key]['S@10']:.2f}", f"{pilot['metrics'][key]['S@1000']:.2f}"]
    for label,key in [('3B float16', 'qwen3b_fp16_description'), ('3B 8-bit', 'qwen3b_int8_description'), ('7B 8-bit', 'qwen7b_int8_description')]
], [1.50, .65, .65, .65])
para('The primary 7B-8-bit minus 3B-8-bit DCG gain is +0.01016, interval [-0.05590, 0.07602]. Against the practical 3B-float16 '
     'baseline, the gain is +0.02296, interval [-0.03758, 0.08226]. Neither establishes an upgrade. The 7B condition recovers six '
     'baseline misses but loses eight baseline hits, giving Success@1000 0.87 versus 0.89. Larger models may change useful clues, '
     'but the present result does not establish a consistent benefit or equivalence. The 100-query training scores are not directly '
     'comparable with the development or batch-01 tables.')
heading('B. Text-only pre-retrieval pilot', 2)
para('A local exploratory ridge pilot uses 27 text-only features, including length, uniqueness, digit/capitalization fractions, hedge '
     'and negation counts, broad entity-type cues, original-query overlap and centered candidate features. A fixed alpha-10 regressor '
     'is evaluated with five grouped folds on batch 00; no development or batch-01 labels enter that run. Out-of-fold DCG is 0.388991 '
     'versus fixed description 0.394048, difference -0.005057, interval [-0.019984, 0.009809]. It does not establish a quality gain.')
para('Such a selector needs one search at inference, but it still requires producing the three candidate variants. The fixed-description '
     'baseline already needs only one search. Therefore reducing the search count relative to the post-retrieval selector alone does '
     'not justify deploying this pilot. It is retained as a negative or uncertain cost-oriented experiment, with saved weights and '
     'fold predictions, rather than substituted into the successful frozen evaluation.')
heading('C. Semantic reranking of fused candidates', 2)
para('Notebook 21 scores fixed RRF\'s top 100 pages with the publisher-pinned MS MARCO MiniLM-L6-v2 cross-encoder [10]. '
     'The query is the unchanged concise description; each document supplies stored title/body text within a 512-token pair budget, '
     'with document-only truncation. Inference uses float32 and batches of 32. Pages are sorted by raw logit, with original RRF '
     'position breaking ties; positions 101–1000 are appended unchanged. No ToT fine-tuning or new BM25 searches are performed.')
para(f"On all 500 batch-01 queries, reranking reaches DCG {rerank['metrics']['reranked']['DCG']:.6f} versus "
     f"RRF {rerank['metrics']['rrf']['DCG']:.6f}. The paired gain is {rerank['paired_vs_rrf']['DCG']['mean_difference']:+.6f}, "
     f"95% interval [{rerank['paired_vs_rrf']['DCG']['paired_bootstrap_95pct_CI'][0]:.6f}, "
     f"{rerank['paired_vs_rrf']['DCG']['paired_bootstrap_95pct_CI'][1]:.6f}], with 110 wins, 108 losses and 282 ties. "
     'This does not establish an improvement over RRF. Success@10 increases from 0.292 to 0.312 (48 gains, 38 losses), '
     'but its paired gain interval [-0.016, 0.056] also includes zero. Success@1 decreases from 0.120 to 0.116. '
     'Success@100 and Success@1000 remain exactly 0.500 and 0.684, as required by the unchanged candidate sets.')
para(f"The 50,000-pair loop took {rerank['elapsed_minutes_this_run']:.2f} minutes on T4. "
     f"{rerank['truncated_pairs']:,} pairs ({100*rerank['truncated_pairs']/rerank['pairs']:.3f}%) exceeded the token budget, "
     'so this evaluates leading-page text rather than complete-page evidence. Truncation alone does not show that omitted '
     'text caused a ranking error. Query 0537 improves from rank 90 to 1, whereas query 0728 falls from 1 to 62. '
     'The mixed outcomes and added inference cost favor retaining RRF as the simpler reference system. '
     'Any reranking recipe chosen after this exploratory analysis needs fresh confirmation.')
heading('D. Compute and reproducibility', 2)
para('Indexing, BM25, RM3 and index-statistics extraction run on Kaggle CPU; supervised fitting and saved-result analyses run locally. '
     'GPU is used for cached LLM generation and cross-encoder inference. Batch-01 generation took 40.2 minutes; the '
     'three-condition model-size generation loop took 29.35 minutes on T4. These are observed run times, not universal latency '
     'benchmarks. CPU retrieval time varies substantially with query and storage behavior; GPU allocation does not accelerate the '
     'Java BM25 code path.')
para('Checkpoints flush completed query work and validate source hashes before reuse. Raw data, large rankings and model caches remain '
     'outside Git; compact metrics, manifests, predictions, code and transparent ridge/scaler JSON are tracked. The public repository '
     'is available in [9]. Reports of earlier setup failures are retained in the experiment log. They are engineering evidence, '
     'not additional retrieval experiments or performance improvements.')

heading('VII. Limitations and Ongoing Work')
para('This evaluation covers English, one Wikipedia corpus, one main LLM family, two fixed LLM prompts and one untuned lexical '
     'configuration. The 500-query model-fitting subset is much smaller than the full training collection. Sequential qid batches '
     'may have different topic or difficulty distributions. Repeated development analysis means future changes evaluated there '
     'must be regarded as exploratory. The independent batch is a public-training holdout and does not substitute for an official '
     'blind test or evidence about real users across languages.')
para('The implemented QPP scores are a limited set with explicitly documented formulas. The negative unsupervised findings do '
     'not rule out stronger query statistics, semantic predictors, better calibration or different candidate generation. Likewise, '
     'a ridge regressor on DCG is only one selection approach. The positive primary result is baseline-specific and trades deeper '
     'coverage for earlier placement. Secondary fusion intervals are unadjusted, and bootstrap intervals condition on the current '
     'fitted systems. Further confirmation should use another unused partition and report all success cutoffs.')
para('The semantic reranker was pretrained on MS MARCO passages rather than these ToT queries and Wikipedia pages. Nearly all '
     'query/page pairs require truncation; facts outside the visible document prefix and targets absent from the candidate pool '
     'cannot be recovered by this configuration. Its uncertain incremental gain motivates controlled work on document evidence '
     'and model transfer, rather than assuming a semantic model must improve retrieval. Batch 01 was already examined before this '
     'extension. Unused qids 1001–1500 remain reserved for confirmation of any newly chosen recipe.')

heading('VIII. Conclusion')
para('The completed experiments answer the project questions with different levels of support. Rewriting substantially improves '
     'the original lexical query on development data (RQ1). The tested unsupervised QPP methods do not beat their strongest fixed '
     'rewrite baselines (RQ2). A frozen supervised selector improves DCG over the predeclared description baseline on an independent '
     '500-query batch, but its advantage over the strongest fixed type observed there remains uncertain and deeper coverage declines '
     '(RQ3). Fixed equal-weight RRF outperforms the selector using the same three searches (RQ4). Semantic reranking yields '
     'the highest point DCG on that batch, but its additional gain over RRF is uncertain and requires extra inference.')
para('The resulting practical recommendation is to retain strong fixed rewrites and fixed fusion as essential baselines for any '
     'claimed selection gain. Candidate coverage, ranking quality and decision-time cost should be evaluated separately. The 7B '
     'and text-only pilots illustrate why plausible changes need paired measurements rather than assumptions. The current evidence '
     'supports a qualified empirical contribution. Fresh confirmation of any subsequently chosen upgrade remains separate from '
     'the completed exploratory results.')

heading('References')
references = [
    '[1] NTCIR ToT Organizers, "NTCIR 2026 Tip-of-the-Tongue Shared Task: Guidelines," 2026. [Online]. Available: https://ntcir-tot.github.io/guidelines. Accessed: Dec. 2, 2026.',
    '[2] N. Arabzadeh, A. Drozdov, M. Bendersky, and M. Zaharia, "Can QPP Choose the Right Query Variant? Evaluating Query Variant Selection for RAG Pipelines," arXiv:2604.22661, 2026, doi: 10.48550/arXiv.2604.22661.',
    '[3] D. Mukhopadhyay, U. K. Ghosh, and S. Chatterjee, "Single-Turn LLM Reformulation Powered Multi-Stage Hybrid Re-Ranking for Tip-of-the-Tongue Known-Item Retrieval," TREC 2025 proceedings. [Online]. Available: https://trec.nist.gov/pubs/trec34/papers/mst.tot.pdf.',
    '[4] B. N. Sotic and J. Kamps, "Hedge Removal, Query Drift, and the Simulation Gap in Tip-of-the-Tongue Retrieval," TREC 2025 proceedings. [Online]. Available: https://trec.nist.gov/pubs/trec34/papers/UAmsterdam.tot.pdf.',
    '[5] S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," Foundations and Trends in Information Retrieval, vol. 3, no. 4, pp. 333–389, 2009, doi: 10.1561/1500000019.',
    '[6] J. Lin, X. Ma, S.-C. Lin, J.-H. Yang, R. Pradeep, and R. Nogueira, "Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations," in Proc. SIGIR, 2021, pp. 2356–2362, doi: 10.1145/3404835.3463238.',
    '[7] Qwen Team, "Qwen2.5-LLM: Extending the Boundary of LLMs," Sep. 2024. [Online]. Available: https://qwenlm.github.io/blog/qwen2.5-llm/.',
    '[8] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," in Proc. SIGIR, 2009, pp. 758–759. [Online]. Available: https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf.',
    '[9] J. Patel, "tot-qpp: QPP-Based Query Variant Selection for Tip-of-the-Tongue Retrieval," project repository, 2026. [Online]. Available: https://github.com/Jainil-Patel1210/tot-qpp.',
    '[10] Sentence Transformers, "cross-encoder/ms-marco-MiniLM-L6-v2," model card, revision 233902d25c440f23af6f7d6e94d2946bac0bee0a. [Online]. Available: https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2.',
]
for reference in references:
    p = para(reference, size=8, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
    # Native link relationships make reference URLs and DOIs usable in Word/PDF.
    for child in list(p._p):
        if child.tag != qn('w:pPr'):
            p._p.remove(child)
    last = 0
    for match in re.finditer(r'https?://\S+|10\.\d{4,9}/[^\s,]+', reference):
        before = p.add_run(reference[last:match.start()]);before.font.size = Pt(8)
        raw = match.group()
        label = raw.rstrip('.')
        url = label if label.startswith('http') else 'https://doi.org/'+label
        rid = p.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
        link = OxmlElement('w:hyperlink');link.set(qn('r:id'), rid)
        run = OxmlElement('w:r');props = OxmlElement('w:rPr')
        size = OxmlElement('w:sz');size.set(qn('w:val'), '16');props.append(size)
        fonts = OxmlElement('w:rFonts');fonts.set(qn('w:ascii'), 'Times New Roman');fonts.set(qn('w:hAnsi'), 'Times New Roman');props.append(fonts)
        run.append(props);t = OxmlElement('w:t');t.text = label;run.append(t);link.append(run);p._p.append(link)
        trailing = p.add_run(raw[len(label):]);trailing.font.size = Pt(8)
        last = match.end()
    after = p.add_run(reference[last:]);after.font.size = Pt(8)
    p.paragraph_format.left_indent = Inches(.14)
    p.paragraph_format.first_line_indent = Inches(-.14)
    p.paragraph_format.space_after = Pt(3)

heading('Reproducibility Note')
para('This draft uses the completed metrics stored under results/baselines, results/variants, results/train and results/heldout. '
     'The primary independent run is reproduced by notebooks/py_sources/18_heldout_frozen_selector.py; fixed fusion by '
     'scripts/evaluate_heldout_rrf.py. Fitted main weights are in results/models/targeted-ridge-weights.json. '
     'The report builder reads the source JSON directly and saves hashes in report_evidence.json. '
     'This working draft includes the validated Notebook 21 exploratory reranking result; any fresh confirmation will be recorded separately.', size=8.5, indent=False)

destination = OUT / 'IR_Project_Report_Draft.docx'
# End the two-column text with a continuous section so Word balances the last
# page instead of leaving all references in one column.
end_section = doc.add_section(WD_SECTION.CONTINUOUS)
end_columns = end_section._sectPr.find(qn('w:cols'))
end_columns.set(qn('w:num'), '1')
doc.save(destination)
evidence = {'generated_date': '2026-12-03', 'format': 'IEEE-style two-column course-project draft',
            'author': 'Jainil Patel', 'sources_sha256': EVIDENCE, 'reranking_status': 'completed exploratory batch-01 result; gain over RRF uncertain',
            'figures': ['paired_dcg_differences', 'heldout_candidate_coverage'], 'reference_count': len(references)}
(OUT / 'report_evidence.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
print('Built:', destination)
print('Paragraphs:', len(doc.paragraphs), 'Tables:', len(doc.tables), 'Figures:', len(doc.inline_shapes))
