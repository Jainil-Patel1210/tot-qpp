import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const ROOT=process.cwd();
const DEP='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1201-1055-0_26.1201.1055.0_x64__3k8sg7r9htsxt/dependencies';
const SKILL='C:/Users/nanda/.codex/plugins/cache/openai-primary-runtime/presentations/26.1201.11735/skills/presentations';
process.env.RUNTIME_NODE_MODULES=DEP+'/node/node_modules';
const {Presentation,PresentationFile}=await import(pathToFileURL(DEP+'/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs'));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(SKILL+'/container_tools/native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs,applyPresentationChartFont,finalizePresentation}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs'));
const TMP=path.join(ROOT,'.cache/presentation-build');
const OUT=path.join(ROOT,'docs/presentation');
await fs.mkdir(TMP,{recursive:true});await fs.mkdir(OUT,{recursive:true});
const load=async p=>JSON.parse(await fs.readFile(path.join(ROOT,p),'utf8'));
const dev=await load('results/variants/llm-rule-dev-comparison.json');
const rm3=await load('results/baselines/rm3-dev-metrics.json');
const held=await load('results/heldout/heldout-batch-01-frozen-selector-metrics.json');
const fusion=await load('results/heldout/heldout-batch-01-rrf-metrics.json');
const ce=await load('results/heldout/rrf-reranker-metrics.json');
const pilot=await load('results/fusion-pilot/metrics.json');
const size=await load('results/train/model-size-pilot-retrieval-metrics.json');
const P=Presentation.create({slideSize:{width:1280,height:720}});
const FONT='Arial',C={navy:'#18364E',ink:'#1F2933',muted:'#596773',teal:'#167D8D',pale:'#F3F6F8',rule:'#CAD3D9',white:'#FFFFFF'};
const none={style:'solid',fill:'none',width:0};
const font=(n,color=C.ink,bold=false)=>({typeface:FONT,fontSize:`${n}pt`,color,bold,insets:0,verticalAlignment:'top',wrap:'word'});
const master=P.masters.add('Academic body');
addSlideNumber(master,{position:{left:1165,top:674,width:45,height:22},style:{...font(10,C.muted),alignment:'right'}});
const layout=P.layouts.add('Academic content');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:64,top:38,width:1150,height:64},style:font(32,C.navy,true)});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:66,top:116,width:1148,height:58},style:font(18,C.muted)});
const sourceSlot=defineLayoutSlot(layout,{name:'Source footnote',type:'body',index:2,position:{left:66,top:676,width:1080,height:22},style:font(10,C.muted)});
const coverMaster=P.masters.add('Academic cover');
const coverLayout=P.layouts.add('Cover');coverLayout.setParentLayoutId(coverMaster.id);
const coverTitle=defineLayoutSlot(coverLayout,{name:'Title',type:'title',index:0,position:{left:72,top:138,width:1135,height:214},style:font(42,C.navy,true)});
const timing=[];
function text(s,t,x,y,w,h,n=20,color=C.ink,bold=false,name='Body text'){
 const shape=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:none});
 shape.text=t;shape.text.style=font(n,color,bold);return shape;
}
function slide(title,subtitle,seconds,cues,sources,foot='Source: Project experiments, NTCIR-19 English ToT'){
 if(title.endsWith('.')||subtitle.endsWith('.'))throw Error('Heading punctuation');
 const s=P.slides.add({layoutId:layout.id});s.background.fill=C.white;
 fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,subtitle);fillLayoutSlot(s,sourceSlot,foot);
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[`Target time: ${seconds} seconds. ${seconds===0?'Backup for questions only.':''}`,...cues],sources});
 timing.push({slide:timing.length+1,title,seconds,cues});return s;
}
function panel(s,heading,body,x,y,w){text(s,heading,x,y,w,42,22,C.navy,true,'Panel heading');text(s,body,x,y+58,w,230,20);}
function table(s,headers,rows,x,y,w,h,widths){
 const numericColumns=headers.map((_,j)=>rows.every(r=>/^[−-]?\d/.test(String(r[j]))));
 const t=s.tables.add({rows:rows.length+1,columns:headers.length,left:x,top:y,width:w,height:h,columnWidths:widths,values:[headers,...rows]});
 t.borders.assign({style:'solid',fill:C.white,width:0});
 for(let i=0;i<=rows.length;i++)for(let j=0;j<headers.length;j++){
  const c=t.getCell(i,j);c.fill=i===0?C.navy:(i%2===0?C.pale:C.white);
  c.text.style={...font(18,i===0?C.white:C.ink,i===0),alignment:numericColumns[j]?'right':'left',verticalAlignment:'middle',insets:12};
 }
 return t;
}
function chart(s,labels,values,x,y,w,h,accent){
 values=values.map(v=>Number(v.toFixed(4)));
 const ch=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories:labels,
 series:[{name:'Mean DCG',values,fill:C.navy,valuesFormatCode:'0.0000'}],hasLegend:false,
 barOptions:{direction:'column',grouping:'clustered',gapWidth:100},
 xAxis:{textStyle:{typeface:FONT,fontSize:'16pt',fill:C.ink},line:{style:'solid',fill:C.rule,width:1}},
 yAxis:{min:0,max:.35,majorUnit:.1,numberFormatCode:'0.00',textStyle:{typeface:FONT,fontSize:'15pt',fill:C.muted},majorGridlines:{style:'solid',fill:'#E4E9ED',width:1}},
 dataLabels:{showValue:true,showCategoryName:false,showSeriesName:false,position:'outEnd',numberFormatCode:'0.0000',numberFormatSourceLinked:false,textStyle:{fontSize:'17pt',typeface:FONT,fill:C.ink}},
 chartFill:C.white,chartLine:none,plotAreaFill:C.white,plotAreaLine:none});
 applyPresentationChartFont(ch,{fontFamily:FONT});
 if(accent!==undefined)ch.series.getItemAt(0).apply({name:'Mean DCG',points:[{idx:accent,fill:C.teal}]});
 return ch;
}
function box(s,label,x,y,w,h,accent=false){
 const b=s.shapes.add({name:'Architecture '+label.split('\n')[0],geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:accent?'#EAF4F5':C.pale,line:{style:'solid',fill:C.navy,width:1.5}});
 b.text=label;b.text.style={...font(18,C.ink),alignment:'center',verticalAlignment:'middle',insets:10};return b;
}
function arrow(s,a,b,fromSide='right',toSide='left',dashed=false){return s.shapes.connect(a,b,{kind:'elbow',fromSide,toSide,line:{style:dashed?'dashed':'solid',fill:C.navy,width:1.5},tail:{type:'triangle',width:'med',length:'med'}});}
const repo='https://github.com/Jainil-Patel1210/tot-qpp';
// 1. A deliberately plain academic cover.
{
 const s=P.slides.add({layoutId:coverLayout.id});s.background.fill=C.white;
 fillLayoutSlot(s,coverTitle,'QPP-Based Query Variant Selection\nfor Tip-of-the-Tongue Retrieval');
 text(s,'Jainil Patel\nStudent ID: 202301205',76,390,950,85,23);
 text(s,'IT550 Information Retrieval\nDhirubhai Ambani University\nProf. Sandip Modha',76,502,1050,100,18,C.muted);
 const r=text(s,'github.com/Jainil-Patel1210/tot-qpp',76,644,1050,30,15,C.teal);r.text.get('github.com/Jainil-Patel1210/tot-qpp').link={uri:repo,isExternal:true};
 const cues=['My project asks how to retrieve an item when the user remembers clues but cannot recall its name. I compare choosing one query rewrite with combining the rankings of several rewrites.'];
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['Target time: 20 seconds.',...cues],sources:[repo,'Final report, abstract and introduction']});timing.push({slide:1,title:'Cover',seconds:20,cues});
}
// 2
{
 const s=slide('Finding an item from an incomplete memory','Known-item retrieval from a long and uncertain description',50,
 ['Use the example as an illustration, not as a query from the evaluated collection. A user might remember a film involving shared dreams and a spinning top but forget the title. The task is to return the correct Wikipedia page. Exact titles are missing, clues can be vague, and false memories or exclusions can mislead lexical matching. The research question is whether rewriting removes enough noise, and whether QPP can identify the most useful rewrite for each individual query.'],['Final report, section I; illustrative example authored for explanation']);
 text(s,'Illustrative query',72,215,680,42,22,C.navy,true,'Panel heading');
 text(s,'“A film about entering other people’s dreams.\nI remember a spinning top near the end.”',72,286,720,180,27);
 panel(s,'Retrieval goal','One correct Wikipedia page\namong 6.4 million pages',870,215,340);
 text(s,'Missing names, noisy clues and uncertain memories challenge lexical search',72,548,1100,72,22,C.teal,true);
}
// 3
{
 const s=slide('Research basis and project question','Query performance prediction (QPP) estimates retrieval quality without relevance labels',50,
 ['Arabzadeh and colleagues provide the main variant-selection framing: predict usefulness without relevance labels and compare with fixed variants and an oracle. Mukhopadhyay and colleagues motivate LLM reformulation followed by multistage retrieval for ToT. I transfer that framing to English NTCIR-19, compare label-free QPP with a supervised selector, and test fixed rank fusion as a strong alternative. I do not compare their numerical results with mine because the collections and metrics differ.'],['Arabzadeh et al., Can QPP Choose the Right Query Variant? https://arxiv.org/abs/2604.22661','Mukhopadhyay et al., Single-Turn LLM Reformulation Powered Multi-Stage Hybrid Re-Ranking for Tip-of-the-Tongue Known-Item Retrieval. https://trec.nist.gov/pubs/trec34/papers/mst.tot.pdf'],'Sources: Arabzadeh et al.; Mukhopadhyay et al.');
 panel(s,'Arabzadeh and colleagues','Can QPP Choose the Right Query Variant?\n\nSelect among variants of one query\nCompare with fixed types and an oracle',72,210,530);
 panel(s,'Mukhopadhyay and colleagues','LLM reformulation for ToT retrieval\n\nRewrite before retrieval\nEvaluate successive ranking stages',690,210,520);
 text(s,'Our study: rewriting, QPP selection, supervised selection and rank fusion',72,555,1135,70,22,C.teal,true);
}
// 4
{
 const s=slide('Dataset and evaluation protocol','NTCIR-19 ToT, English Wikipedia collection',45,
 ['The corpus contains exactly 6,407,814 pages. The collection offers 4,000 training queries and 500 development queries. I fit the selector on only the first 500 training queries, grouping all variants of a query together in cross-validation. After freezing the fitted weights, I test on a separate 500-query batch from public train. This is a public-training holdout, not the official hidden test. All systems return up to 1,000 pages.'],['Final report, section III and table I','https://ntcir-tot.github.io/guidelines']);
 text(s,'6,407,814 Wikipedia pages',72,202,1120,66,30,C.navy,true);
 table(s,['Partition','Queries','Purpose'],[['Available train collection','4,000','Public training pool'],['Train batch 00','500','Fit model; grouped CV'],['Development','500','Analyze variants and selectors'],['Separate batch 01','500','Frozen selection; later fusion tests']],72,305,1135,255,[420,150,565]);
 text(s,'One target page per query. Same BM25 index and retrieval depth across comparisons.',72,592,1135,44,18,C.muted);
}
// 5
{
 const s=slide('System architecture','Three BM25 searches supply alternative selection and fusion paths',70,
 ['Follow the top row from the original query to three variants: deterministic keywords, normalized Qwen keywords, and a concise Qwen description. Each variant searches the same Lucene BM25 index. The post-retrieval selector uses features from all three searches and returns one list. RRF instead combines rank positions from the lists. The optional MiniLM stage scores the fused top 100 pages using the concise description. We compare pure reranking with blending lexical and semantic scores. We have not built a full-corpus dense embedding index. Labels enter offline ridge training and final evaluation only.'],['Final report, figure 1 and section IV','scripts/fusion_improvement_pilot.py']);
 const q=box(s,'Original ToT\nquery',65,210,180,82),v=box(s,'Rule keywords\nLLM keywords\nLLM description',300,190,245,125),bm=box(s,'BM25 searches\nShared Lucene index',610,210,260,82),lists=box(s,'Three ranked lists\nTop 1,000 each',935,210,270,82);
 arrow(s,q,v);arrow(s,v,bm);arrow(s,bm,lists);
 const sel=box(s,'QPP / ridge selector\nChoose one existing list',430,395,320,100),rrf=box(s,'RRF, k = 60\nCombine rank positions',885,395,320,100,true);
 arrow(s,lists,sel,'bottom','top');arrow(s,lists,rrf,'bottom','top');
 const ceBox=box(s,'MiniLM cross-encoder (CE)\nScore top 100; rerank or blend',855,545,350,100,true);arrow(s,rrf,ceBox,'bottom','top');
 text(s,'Qwen2.5-3B-Instruct produces\nthe two LLM variants',65,330,490,64,17,C.muted);
 text(s,'Offline: 500 labeled training queries fit the ridge selector\nInference uses no relevance labels',65,553,755,76,18,C.muted);
}
// 6
{
 const s=slide('How the selection and fusion methods differ','QPP predicts usefulness; RRF aggregates evidence across lists',55,
 ['QPP means query performance prediction. Pre-retrieval methods use term statistics such as IDF and simplified clarity. Post-retrieval methods use score spreads, top scores and score gaps. The supervised version adds variant identity and length features, standardizes 17 features, and fits ridge regression to observed training DCG. Five grouped folds select the model. RRF uses no fitted relevance weights: a high document rank contributes one divided by sixty plus its rank. A page supported by several rewrites can move upward. Both the main post-retrieval selector and RRF already require all three searches.'],['Final report, section IV','results/models/targeted-ridge-weights.json','Cormack et al. https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf']);
 panel(s,'QPP and supervised selection','Term statistics or retrieved-score features\n\nRidge: 17 features, 500 training queries\nFive folds grouped by query ID\nReturn the highest-predicted variant',72,205,550);
 panel(s,'Reciprocal rank fusion','RRF(d) = Σ 1 / (60 + rankᵥ(d))\n\nEqual contribution from each list\nNo raw BM25-score calibration\nNo fitted relevance weights',690,205,520);
 text(s,'The main selector and RRF each require three BM25 searches per query',72,586,1125,45,21,C.teal,true);
}
// 7
{
 const s=slide('Metrics reward early target placement','Each query has one relevant page; absent targets receive zero',40,
 ['DCG stands for discounted cumulative gain. For a target at rank r, DCG is one over log base two of r plus one. Reciprocal rank is one over r. I average these per-query values. Success at k is the fraction of queries with the target at or above rank k. DCG rewards moving targets upward, while Success at 1,000 measures retained coverage. Confidence intervals use paired bootstrap samples of complete queries, so every sampled query contributes both systems’ scores.'],['Final report, section III-C']);
 table(s,['Metric','Definition','Interpretation'],[['Mean DCG','1 / log₂(r + 1)','Rank quality'],['Mean reciprocal rank','1 / r','Strong top-rank reward'],['Success@k','Target rank ≤ k','Fraction of successful queries']],72,215,1135,235,[370,350,415]);
 text(s,'Example DCG values',72,505,600,40,22,C.navy,true,'Panel heading');
 text(s,'Rank 1: 1.000       Rank 10: 0.289       Rank 100: 0.150',72,562,1135,45,22);
 text(s,'Uncertainty: paired query bootstrap, 10,000 resamples, 95% intervals',72,625,1135,30,16,C.muted);
}
// 8
{
 const s=slide('Rewriting gives the largest development gain','Development set, 500 queries; mean DCG',55,
 ['Compare all bars within this development set. The original query reaches only 0.0728 DCG. Rule keywords already reach 0.2170, and the fixed concise LLM description reaches 0.2882, about four times the original. RM3 pseudo-relevance feedback performs worse at 0.0338. It expands from initially retrieved documents, so poor initial rankings can introduce unhelpful terms, although rank changes alone do not prove that cause. Normalizing separators in LLM keywords also helps. Rewriting gives the clearest gain, before asking whether per-query selection adds value.'],['results/variants/llm-rule-dev-comparison.json, fixed metrics','results/baselines/rm3-dev-metrics.json']);
 chart(s,['Original','BM25 + RM3','Rule keywords','LLM keywords','LLM description'],[dev.fixed.original.DCG,rm3.DCG,dev.fixed.keywords.DCG,dev.fixed.llm_keywords_normalized.DCG,dev.fixed.llm_description.DCG],65,210,830,395,4);
 text(s,'About 4×',945,260,275,70,34,C.teal,true);
 text(s,'DCG versus the\noriginal query',945,343,275,90,22);
 text(s,'The tested unsupervised QPP methods did not beat their strongest fixed rewrite',72,614,1135,45,19,C.navy,true);
}
// 9
{
 const m=fusion.metrics;
 const s=slide('Frozen selection helps one baseline; RRF is stronger','Separate public-training batch, 500 queries',60,
 ['These are different queries from the previous slide. The fixed model improves DCG over its predeclared description baseline by 0.0149, and the paired interval excludes zero. However, normalized keywords become the strongest fixed type on this batch. The selector’s advantage over that type remains uncertain. It also loses seven targets at depth 1,000 compared with descriptions. Fixed RRF reaches 0.2638 and improves over the selector using the same three searches. This shows why comparing only with the original noisy query would overstate the benefit of selection.'],['results/heldout/heldout-batch-01-frozen-selector-metrics.json','results/heldout/heldout-batch-01-rrf-metrics.json']);
 const keys=[['Description','fixed_description'],['LLM keywords','fixed_llm_keywords_normalized'],['Frozen ridge','frozen_selector'],['Fixed RRF','fixed_rrf']];
 table(s,['Method','DCG','S@10','S@1000'],keys.map(([label,k])=>[label,m[k].DCG.toFixed(4),(100*m[k]['S@10']).toFixed(1)+'%',(100*m[k]['S@1000']).toFixed(1)+'%']),72,225,770,315,[305,155,155,155]);
 text(s,'Selector vs description',900,225,315,65,21,C.navy,true,'Panel heading');text(s,'+0.0149 DCG\n95% CI [0.0019, 0.0284]',900,315,315,110,20);
 text(s,'Gain over the strongest\nfixed type remains uncertain',900,460,315,110,18,C.muted);
 text(s,'Primary model stays frozen. RRF is a secondary comparison with no fitted weights.',72,597,1135,50,18,C.muted);
}
// 10
{
 const pm=pilot.metrics;
 const s=slide('Combining RRF and neural scores looks promising','Exploratory method search on the same batch; fresh confirmation remains necessary',65,
 ['The fixed MiniLM cross-encoder alone gives only a small uncertain gain over RRF. Combining evidence is more effective on this examined batch. Equal-weight fusion of the two orderings reaches 0.3095. A blend with seventy-five percent normalized cross-encoder score and twenty-five percent normalized RRF score reaches 0.3135. Its unadjusted paired gain interval excludes zero, but I selected the method and weight on this batch, so that interval cannot independently validate the winner. Top-1 and top-10 success rise, while top-1,000 coverage remains fixed because only the same top 100 reorder. No new-query confirmation result appears in this presentation.'],['results/fusion-pilot/metrics.json, all 11 configurations and paired intervals','results/heldout/rrf-reranker-metrics.json']);
 chart(s,['RRF','CE only','Rank fusion','Score blend'],[pm.rrf_k60.DCG,pm.cross_encoder_replace.DCG,pm.rrf_ce_rank_fusion_k60.DCG,pm.rrf_ce_minmax_alpha075.DCG],65,215,830,385,3);
 text(s,'Score blend',945,240,275,46,23,C.navy,true,'Panel heading');
 text(s,'75% CE + 25% RRF\n\nS@1: 12.0% to 17.8%\nS@10: 29.2% to 36.8%\nS@1000: 68.4% unchanged',945,307,285,230,19);
 text(s,'Gain vs RRF: +0.0497 DCG, unadjusted 95% CI [0.0302, 0.0692]',72,616,1135,42,18,C.teal,true);
}
// 11
{
 const s=slide('Coverage and document evidence limit further gains','Reranking can only reorder the candidate pages it receives',45,
 ['RRF contains the target for 342 of 500 queries. The union of the three lists contains 383, so truncating fusion to 1,000 loses 41 targets that exist somewhere in the union. All three lists miss another 117 targets. The simple round-robin tail did not fix this: it gained two targets and displaced eight. Almost all cross-encoder page pairs exceeded the 512-token budget, so it mostly judged page beginnings. That does not prove truncation caused errors. These limits separate candidate generation from ranking and motivate controlled passage-level and retrieval experiments.'],['results/heldout/heldout-batch-01-rrf-metrics.json','results/heldout/rrf-reranker-metrics.json','results/fusion-pilot/metrics.json']);
 panel(s,'Candidate coverage','342 / 500 targets in RRF\n383 / 500 in the list union\n\n117 targets absent from all lists\nReranking cannot recover them',72,215,540);
 panel(s,'Evidence visible to MiniLM','512-token query/page budget\n99.826% of pairs require truncation\n\nMostly leading-page evidence\n63.62 minutes on T4 for 50,000 pairs',690,215,520);
 text(s,'The round-robin tail recovered 2 targets and displaced 8',72,588,1135,42,21,C.teal,true);
}
// 12
{
 const s=slide('Conclusions and future work','Strong rewriting gains, qualified selection gains, and promising exploratory fusion',45,
 ['The clearest completed result is that fixed rewrites substantially improve lexical retrieval. The unsupervised predictors I tested do not beat strong fixed rewrites. Supervised selection improves one baseline but remains sensitive to the comparison and the cutoff. Fixed RRF is a strong alternative, and lexical-semantic score fusion is a promising exploratory extension. The next scientific step is independent confirmation of the selected recipe. Beyond that, I would test passage-aware reranking, training-only BM25 or lead-index pilots, and diverse rewrites. Full-corpus dense retrieval remains future work. I will stop here and welcome questions.'],['Final report, conclusions and limitations','Repository: '+repo]);
 panel(s,'What the experiments establish','Fixed rewrites give the clearest gains\nTested unsupervised QPP falls short\nSelection gains depend on the baseline\nHybrid fusion needs confirmation',72,215,550);
 panel(s,'Next research steps','Confirm the selected blend independently\nTest evidence beyond page beginnings\nTune retrieval on training queries\nEvaluate additional candidate diversity',690,215,520);
 text(s,'github.com/Jainil-Patel1210/tot-qpp',72,601,1135,34,17,C.teal);
}
// Backup slides, outside the ten-minute speaking plan.
{
 const s=slide('Backup: main references','Research papers behind the framing and core methods',0,
 ['Use for questions about prior work. The report contains the complete six-paper bibliography.'],['Final report, references'],'Sources: Research papers listed on this slide');
 text(s,'1. Arabzadeh et al.  Can QPP Choose the Right Query Variant?\n    arxiv.org/abs/2604.22661\n\n2. Mukhopadhyay et al.  Single-Turn LLM Reformulation for ToT\n    trec.nist.gov/pubs/trec34/papers/mst.tot.pdf\n\n3. Cormack et al.  Reciprocal Rank Fusion\n    cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf\n\n4. Robertson and Zaragoza.  BM25 and Beyond\n    doi.org/10.1561/1500000019',72,205,1135,420,19);
}
{
 const s=slide('Backup: larger-model and precision pilot','100 sampled training queries; scores differ from the 500-query result slides',0,
 ['The 7B result is numerically higher but uncertain. The same-precision gain is 0.0102 with interval minus0.0559 to0.0760. Against existing3B FP16 the interval also crosses zero. This does not prove that larger models fail, or that quantization preserves quality. I retain the original3B recipe rather than assume a model-size upgrade.'],['results/train/model-size-pilot-retrieval-metrics.json']);
 table(s,['Condition','DCG','S@10','S@1000'],[['3B FP16','0.3964','44%','89%'],['3B INT8','0.4092','41%','84%'],['7B INT8','0.4194','46%','87%']],72,230,1135,240,[470,220,220,225]);
 text(s,'7B INT8 vs 3B INT8: +0.0102 DCG, 95% CI [−0.0559, 0.0760]',72,526,1135,70,22,C.navy,true);
 text(s,'Neither comparison establishes an upgrade',72,608,1135,35,19,C.muted);
}
{
 const s=slide('Backup: implementation and interpretation','Details for questions about training, compute and validation',0,
 ['The learned model is a fitted standardized ridge regressor, not a fine-tuned language model. The saved JSON contains17 coefficients, intercept, feature order and scaler values. Pretrained Qwen generates text and pretrained MiniLM scores query-page pairs. RRF merges three BM25 rankings; the project has no full-corpus dense index. Grouped folds prevent variants of one query from crossing training and validation folds. Bootstrap intervals condition on fitted models and this query pool. Reported parameter-search intervals do not confirm the winning configuration.'],['results/models/targeted-ridge-weights.json','Final report, sections III-IV and VII']);
 table(s,['Question','Answer'],[['What did we train?','A standardized ridge regressor for variant selection'],['What used the GPU?','Qwen rewrite generation and MiniLM pair scoring'],['Did RRF use dense retrieval?','It combined ranks from three BM25 searches'],['Why group cross-validation?','All variants of one query must stay in one fold'],['Are the holdout queries hidden test data?','They form a separate batch within public train']],72,215,1135,360,[455,680]);
}
if(timing.slice(0,12).reduce((a,b)=>a+b.seconds,0)!==600)throw Error('Timing must total600 seconds');
await fs.writeFile(path.join(OUT,'Presentation_Timing.json'),JSON.stringify(timing,null,2));
const candidate=path.join(TMP,'candidate.pptx');
await (await PresentationFile.exportPptx(P)).save(candidate);
const final=path.join(OUT,'IR_Project_Presentation_Final.pptx');
const receipt=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:final,
 pythonExecutable:DEP+'/python/python.exe',
 integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...[4,7,9,14,15].flatMap(n=>['--require-native-table-slide',String(n)])],
 requiredNativeTableOwnerSlides:[4,7,9,14,15],requiredNativeChartOwnerSlides:[8,10],
 nativeChartTargetApplication:'portable',
 fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,
 materializeLiteralChartWorkbooks:true,
 chartSources:{'ppt/slides/charts/chart1.xml':'Project development metrics: results/variants/llm-rule-dev-comparison.json and results/baselines/rm3-dev-metrics.json. Mean DCG across 500 development queries, rounded to four decimals.',
 'ppt/slides/charts/chart2.xml':'Project exploratory fusion metrics: results/fusion-pilot/metrics.json. Mean DCG across 500 examined batch 01 queries, rounded to four decimals. Winner selected on this batch.'},
 receiptPath:path.join(TMP,'final-validation-final.json')});
console.log(JSON.stringify({final,slides:P.slides.items.length,mainMinutes:10,receipt},null,2));
