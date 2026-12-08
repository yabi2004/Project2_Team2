"""Render the measured final results in a two-column IEEE-style course report."""
import argparse,csv,json,re,html,hashlib,subprocess,shutil
from pathlib import Path
from reportlab.platypus import (BaseDocTemplate,PageTemplate,Frame,Paragraph,Spacer,
                               Table,TableStyle,PageBreak,NextPageTemplate,FrameBreak,KeepTogether)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER,TA_JUSTIFY
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing,Rect,String,Line
from reportlab.graphics import renderPDF
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter
from report_research_analysis import analyze

ROOT=Path(__file__).resolve().parents[1]
# Embed the installed Times faces for portable, publication-quality text.
font_root=Path('C:/Windows/Fonts')
for face,file in [('Times-Roman','times.ttf'),('Times-Bold','timesbd.ttf'),('Times-Italic','timesi.ttf'),('Times-BoldItalic','timesbi.ttf')]:
    if not (font_root/file).exists():
        raise FileNotFoundError('Report build requires embeddable Times New Roman fonts: '+str(font_root/file))
    pdfmetrics.registerFont(TTFont(face,str(font_root/file)))
pdfmetrics.registerFontFamily('Times-Roman',normal='Times-Roman',bold='Times-Bold',italic='Times-Italic',boldItalic='Times-BoldItalic')
from reportlab import rl_config
rl_config.canvas_basefontname='Times-Roman'
parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true')
parser.add_argument('--pdftoppm',default=shutil.which('pdftoppm'),help='Optional Poppler executable for matching PNG figures')
args=parser.parse_args()
FINAL=ROOT/'results/final'
if not args.preview and not (FINAL/'completion.json').exists():raise RuntimeError('Final notebook must complete first')
if not args.preview:
    notebook=json.loads((ROOT/'notebooks/Project2_Team2.ipynb').read_text(encoding='utf-8'))
    code=[c for c in notebook['cells'] if c['cell_type']=='code']
    if [c.get('execution_count') for c in code]!=list(range(1,len(code)+1)) or any(o['output_type']=='error' for c in code for o in c.get('outputs',[])):
        raise RuntimeError('Every final-notebook code cell must complete in order without errors')
base={'unsw':ROOT/'results/unsw','cic':ROOT/'results','phishing':ROOT/'phishing_results','transfer':ROOT/'results/cross_dataset'} if args.preview else {n:FINAL/n for n in ['unsw','cic','phishing','transfer']}
OUT=ROOT/'data/report_preview' if args.preview else ROOT/'report';OUT.mkdir(parents=True,exist_ok=True)
CHARTS=OUT/'charts' if args.preview else ROOT/'figures/report'
CHARTS.mkdir(parents=True,exist_ok=True)
def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def series(p):return {r['']:float(r['0']) for r in rows(p)}
def f(x):return float(x)
def fmt(x):return f'{f(x):.4f}'
def pct(x):return f'{f(x)*100:.2f}%'
binary={k:rows(base[k]/('test/comparison.csv' if k=='unsw' else 'binary_comparison.csv')) for k in ['unsw','cic','phishing']}
cvkey=lambda k:'cv_f1_mean' if k=='unsw' else 'cv_mean'
winners={k:max(v,key=lambda r:f(r[cvkey(k)])) for k,v in binary.items()}
names={'svm':'SVM','knn':'k-NN','naive_bayes':'Naive Bayes','logistic_regression':'Logistic regression','decision_tree':'Decision tree','random_forest':'Random Forest','gradient_boosting':'Histogram boosting','mlp':'MLP','Support Vector Machine':'SVM','Deep Residual Network':'Residual net','Deep 1D CNN':'1D CNN'}
nice=lambda s:names.get(s,s)
transfer=rows(base['transfer']/'comparison.csv')
primary=[r for r in transfer if r['variant']=='packet_duration_primary']
source=next(r for r in primary if r['dataset'].startswith('UNSW'));target=next(r for r in primary if r['dataset'].startswith('CIC'))
mc_unsw=rows(base['unsw']/'multiclass/test/comparison_test.csv')
mc_cic=rows(base['cic']/'multiclass_comparison.csv')
uw=max(mc_unsw,key=lambda r:f(r['cv_macro_f1_mean']));cw=max(mc_cic,key=lambda r:f(r['cv_macro_f1']))
per=rows(base['unsw']/'multiclass/test/per_class_test.csv')
reg=rows(base['unsw']/'regression/test/comparison_test.csv');rw=min(reg,key=lambda r:f(r['cv_log_mae']))
km_unsw=json.loads((base['unsw']/'unsupervised/official_test_metrics.json').read_text())
km_cic=series(base['cic']/'kmeans_metrics.csv');km_phi=series(base['phishing']/'kmeans_metrics.csv')
phi_split=rows(base['phishing']/'split_counts.csv')
neg=next(int(r['held_out_test_20pct']) for r in phi_split if r['label']=='Legitimate')
pos=next(int(r['held_out_test_20pct']) for r in phi_split if r['label']=='Phishing')
variants=rows(base['phishing']/'feature_subset_comparison.csv')
screen=rows(base['phishing']/'single_feature_screen.csv')
values={}
research=analyze()
values.update(STANDARDIZED_F1=f'{research["prevalence_sensitivity"]["source_rates_target_prevalence_f1"]:.4f}',
              PREVALENCE_PP=f'{100*research["prevalence_sensitivity"]["prevalence_component"]:.2f}',
              REMAINING_PP=f'{100*research["prevalence_sensitivity"]["remaining_component"]:.2f}')
for key,label in [('unsw','UNSW'),('cic','CIC'),('phishing','PHISH')]:
    path=base[key]/('unsupervised/pca_variance.csv' if key=='unsw' else 'pca_variance.csv')
    if args.preview and not path.exists():path=FINAL/key/'pca_variance.csv'
    values[label+'_PCA']='/'.join(f'{float(list(r.values())[-1])*100:.1f}' for r in rows(path))+'%'
for key,label in [('unsw','UNSW'),('cic','CIC'),('phishing','PHISH')]:
    r=winners[key];values.update({label+'_WINNER':nice(r['model']),label+'_F1':fmt(r['f1']),label+'_RECALL':pct(r['recall']),label+'_FPR':pct(r['false_positive_rate'])})
values.update(TRANSFER_SOURCE_F1=fmt(source['f1']),TRANSFER_TARGET_F1=fmt(target['f1']),
    TRANSFER_DROP_PP=f'{(f(source["f1"])-f(target["f1"]))*100:.2f}',TRANSFER_TARGET_FPR=pct(target['false_positive_rate']),TRANSFER_TARGET_AUC=fmt(target['roc_auc']),
    BASELINE_F1=fmt(2*.16866/(1+.16866)),PHISH_NEGATIVES=f'{neg:,}',PHISH_FP=str(round(f(winners['phishing']['false_positive_rate'])*neg)),PHISH_FN=str(round((1-f(winners['phishing']['recall']))*pos)),
    UNSW_MC_WINNER={'class_weight':'class weighting','smotenc':'SMOTENC','undersampling':'undersampling'}[uw['strategy']],UNSW_MC_F1=fmt(uw['test_macro_f1']),
    CIC_MC_WINNER=cw['strategy'],CIC_MC_F1=fmt(cw['test_macro_f1']),
    ANALYSIS_RECALL=pct(next(r['recall'] for r in per if r['strategy']==uw['strategy'] and r['attack_cat']=='Analysis')),
    BACKDOOR_RECALL=pct(next(r['recall'] for r in per if r['strategy']==uw['strategy'] and r['attack_cat']=='Backdoor')),
    UNSW_KM_P=fmt(km_unsw['precision']),UNSW_KM_R=fmt(km_unsw['recall']),UNSW_KM_F1=fmt(km_unsw['f1']),
    REG_WINNER=rw['model'].capitalize(),REG_LOG_MAE=fmt(rw['normal_test_mae_log']),REG_R2=fmt(rw['normal_test_r2_bytes']),REG_ANOMALY_F1=fmt(rw['residual_attack_f1']),
    SINGLE_FEATURE_ACCURACY=pct(next(r['validation_accuracy'] for r in screen if r['feature']=='URLSimilarityIndex')),
    TOP10_F1=fmt(next(r['f1'] for r in variants if r['variant']=='Top 10' and r['split']=='Test')),
    ABLATION_F1=fmt(next(r['f1'] for r in variants if r['variant']=='Without selected derived scores' and r['split']=='Test')))
text=json.loads((ROOT/'report/report_text.json').read_text(encoding='utf-8'))
def substitute(s):
    for k,v in values.items():s=s.replace('{{'+k+'}}',v)
    if '{{' in s:raise ValueError(s)
    return s
styles={
 'body':ParagraphStyle('body',fontName='Times-Roman',fontSize=10,leading=12,alignment=TA_JUSTIFY,spaceAfter=5,firstLineIndent=10),
 'abstract':ParagraphStyle('abstract',fontName='Times-Bold',fontSize=9,leading=10.8,alignment=TA_JUSTIFY,spaceAfter=8),
 'heading':ParagraphStyle('heading',fontName='Times-Bold',fontSize=10,leading=12,alignment=TA_CENTER,spaceBefore=10,spaceAfter=6,keepWithNext=True),
 'sub':ParagraphStyle('sub',fontName='Times-Italic',fontSize=10,leading=12,spaceBefore=7,spaceAfter=4,keepWithNext=True),
 'title':ParagraphStyle('title',fontName='Times-Roman',fontSize=20,leading=23,alignment=TA_CENTER,spaceAfter=8),
 'author':ParagraphStyle('author',fontName='Times-Roman',fontSize=11,leading=13,alignment=TA_CENTER,spaceAfter=4),
 'caption':ParagraphStyle('caption',fontName='Times-Roman',fontSize=8,leading=9.5,spaceBefore=4,spaceAfter=7),
 'table':ParagraphStyle('table',fontName='Times-Roman',fontSize=7.4,leading=8.5),
 'tablehead':ParagraphStyle('tablehead',fontName='Times-Bold',fontSize=7.4,leading=8.5),
 'ref':ParagraphStyle('ref',fontName='Times-Roman',fontSize=8.5,leading=10,leftIndent=12,firstLineIndent=-12,spaceAfter=5),
}
def P(s,style='body'):return Paragraph(html.escape(substitute(s)),styles[style])
story=[];plain=[]
def add(s,style='body'):story.append(P(s,style));plain.append(substitute(s))
def table(caption,data,widths):
    wrapped=[[P(str(c),'tablehead' if i==0 else 'table') for c in row] for i,row in enumerate(data)]
    t=Table(wrapped,colWidths=widths,repeatRows=1,hAlign='CENTER')
    t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.6,colors.black),('LINEBELOW',(0,0),(-1,0),.4,colors.black),
                          ('LINEBELOW',(0,-1),(-1,-1),.6,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),
                          ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),
                          ('LEFTPADDING',(0,0),(-1,-1),3),('RIGHTPADDING',(0,0),(-1,-1),3)]))
    story.append(KeepTogether([P(caption,'caption'),t,Spacer(1,6)]));plain.append(caption)
    plain.extend(' | '.join(map(str,r)) for r in data)
def save_chart(d,number):
    path=CHARTS/f'figure_{number}'
    renderPDF.drawToFile(d,str(path.with_suffix('.pdf')))
    if args.pdftoppm:
        subprocess.run([args.pdftoppm,'-singlefile','-r','300','-png',str(path.with_suffix('.pdf')),str(path)],check=True,capture_output=True)

def chart(labels,series_,caption):
    d=Drawing(252,154);left=28;bottom=29;top=127;right=247
    palette=[colors.HexColor('#1c577a'),colors.HexColor('#a65127'),colors.HexColor('#71826b')]
    for v in [0,.25,.5,.75,1]:
        yy=bottom+(top-bottom)*v;d.add(Line(left,yy,right,yy,strokeColor=colors.HexColor('#dddddd'),strokeWidth=.4));d.add(String(left-5,yy-2,f'{v:g}',textAnchor='end',fontName='Times-Roman',fontSize=7))
    width=(right-left)/len(labels);bw=min(20,(width-10)/len(series_))
    for j,(name,nums) in enumerate(series_):
        for i,v in enumerate(nums):
            x=left+width*(i+.5)+(j-len(series_)/2)*bw
            d.add(Rect(x,bottom,bw-1,(top-bottom)*v,fillColor=palette[j],strokeColor=None))
        x=left+j*74;d.add(Rect(x,142,7,5,fillColor=palette[j],strokeColor=None));d.add(String(x+10,141,name,fontName='Times-Roman',fontSize=7))
    for i,label in enumerate(labels):d.add(String(left+width*(i+.5),bottom-13,label,fontName='Times-Roman',fontSize=8,textAnchor='middle'))
    number=re.match(r'Fig\. (\d+)',caption).group(1)
    save_chart(d,number)
    story.append(KeepTogether([d,P(caption,'caption')]))
    plain.append(caption)

def importance_chart():
    ranking=sorted(series(base['phishing']/'feature_importance.csv').items(),key=lambda item:item[1],reverse=True)[:10]
    d=Drawing(252,180);left=100;right=246;bottom=25;top=174
    for v in [0,.1,.2]:
        x=left+(right-left)*v/.25
        d.add(Line(x,bottom,x,top,strokeColor=colors.HexColor('#dddddd'),strokeWidth=.4))
        d.add(String(x,13,f'{v:.1f}',textAnchor='middle',fontName='Times-Roman',fontSize=7))
    for i,(name,value) in enumerate(reversed(ranking)):
        y=bottom+i*15
        d.add(Rect(left,y,(right-left)*value/.25,10,fillColor=colors.HexColor('#1c577a'),strokeColor=None))
        d.add(String(left-4,y+2,name,textAnchor='end',fontName='Times-Roman',fontSize=7.5))
    d.add(String(173,1,'Summed impurity importance',textAnchor='middle',fontName='Times-Roman',fontSize=7))
    save_chart(d,4)
    caption='Fig. 4. Top ten phishing inputs ranked by the training-fitted Random Forest. Encoded TLD contributions are summed; importance is predictive association, not causality.'
    story.append(KeepTogether([d,P(caption,'caption')]))
    plain.append(caption)
def compact_params(raw):
    try:
        import ast
        obj=json.loads(raw) if raw.lstrip().startswith('{"') else ast.literal_eval(raw)
    except Exception:return raw
    keys={'model__min_samples_leaf':'leaf','model__max_depth':'depth','model__var_smoothing':'smooth','model__hidden_layer_sizes':'hidden','model__learning_rate':'rate','model__max_leaf_nodes':'leaves','model__n_neighbors':'k','model__weights':'weights','model__alpha':'alpha','model__gamma':'gamma','model__C':'C','model__lr':'lr'}
    return ', '.join(f'{keys.get(k,k)}={v}' for k,v in obj.items())

def insert(kind):
    if kind=='BINARY_NARRATIVE_END':
        insert('FIG_BINARY')
        insert('BINARY_TABLES')
    elif kind=='MULTICLASS_AND_PERCLASS':
        insert('MULTICLASS_TABLE')
        data=[['UNSW class','n','Prec.','Recall','F1']]
        for r in per:
            if r['strategy']==uw['strategy']:
                data.append([r['attack_cat'],r['support'],fmt(r['precision']),fmt(r['recall']),fmt(r['f1'])])
        table('TABLE IV. CLASS-WEIGHTED RANDOM FOREST: OFFICIAL UNSW TEST',data,[76,38,46,46,46])
    elif kind=='RESEARCH_ANALYSIS':
        d=Drawing(252,160); left=35;right=244;bottom=35;top=132
        for v in [0,.25,.5,.75,1]:
            y=bottom+(top-bottom)*v
            d.add(Line(left,y,right,y,strokeColor=colors.HexColor('#dddddd'),strokeWidth=.4))
            d.add(String(left-5,y-2,f'{v:.2f}',textAnchor='end',fontName='Times-Roman',fontSize=7))
        vals=research['prevalence_sensitivity']
        nums=[vals['source_observed_f1'],vals['source_rates_target_prevalence_f1'],vals['target_observed_f1']]
        for i,(value,name) in enumerate(zip(nums,['Source','Reweighted','Target'])):
            x=left+17+i*70
            d.add(Rect(x,bottom,36,(top-bottom)*value,fillColor=colors.HexColor(['#1c577a','#71826b','#a65127'][i]),strokeColor=None))
            d.add(String(x+18,bottom+(top-bottom)*value+5,f'{value:.4f}',textAnchor='middle',fontName='Times-Roman',fontSize=8))
            d.add(String(x+18,bottom-12,name,textAnchor='middle',fontName='Times-Roman',fontSize=8))
        d.add(String(35,147,'Primary frozen model: F1',fontName='Times-Bold',fontSize=9))
        save_chart(d,5)
        caption='Fig. 5. Observed source and target F1 with an intermediate analytical reweighting to 16.866% attack prevalence, keeping source recall and FPR fixed. The middle bar is calculated, not a new model evaluation.'
        story.append(KeepTogether([d,P(caption,'caption')]));plain.append(caption)
        data=[['Operating point','TN','FP','FN','TP']]
        for r in research['confusion_and_intervals']:
            data.append([r['label'],*[f'{r[k]:,}' for k in ['tn','fp','fn','tp']]])
        table('TABLE VIII. HELD-OUT CONFUSION COUNTS',data,[76,44,44,44,44])
        add('UNSW full is histogram boosting; other rows are Random Forest. Transfer rows use the same three-feature model. CIC-within and PhiUSIIL counts are reconstructed from saved rates and supports, not new per-row predictions.','caption')
        data=[['Operating point','Recall: 95% CI (%)','FPR: 95% CI (%)']]
        for r in research['confusion_and_intervals']:
            data.append([r['label'],*[f'{100*r[k][0]:.4f}-{100*r[k][1]:.4f}' for k in ['recall_ci','fpr_ci']]])
        table('TABLE IX. CONDITIONAL WILSON INTERVALS',data,[76,88,88])
        add('Two-sided 95% intervals conditional on fixed fits and independent rows. Dependence, retraining variation, model selection, and distribution shift are not included.','caption')
    elif kind=='DATA_TABLE':
        table('TABLE I. DATA AND MODEL-TRAINING SCOPE',[
            ['Dataset','Input / cleaned','Model training','Test'],['UNSW','175,341 + 82,332','175,341; SVM/k-NN 10,000','82,332'],
            ['CIC','2,830,743 / 2,519,404','30,000 binary','100,000'],['PhiUSIIL','235,795 / 234,562','30,000','46,913']],[40,75,77,60])
    elif kind=='FIG_PREVALENCE':
        chart(['UNSW','CIC','PhiUSIIL'],[('Attack fraction',[45332/82332,.16866,pos/(pos+neg)])],
              'Fig. 1. Positive-class prevalence in the evaluated test partitions. The positive class is attack or phishing; the different base rates affect precision and F1.')
    elif kind=='BINARY_TABLES':
        story.extend([NextPageTemplate('wide'),PageBreak()])
        add('TABLE II. FULL BINARY MODEL COMPARISON','heading')
        for key,label in [('unsw','UNSW-NB15'),('cic','CIC-IDS2017'),('phishing','PhiUSIIL')]:
            data=[['Model','Best setting','CV F1 mean / SD','Prec.','Recall','F1','FPR','AUC','Acc.','Fit s','Pred. ms']]
            for r in binary[key]:
                cv=cvkey(key);std='cv_f1_std' if key=='unsw' else 'cv_std';pars='best_hyperparameters' if key=='unsw' else 'best_parameters';timing='prediction_seconds_per_10000' if key=='unsw' else 'predict_seconds_per_10000'
                data.append([nice(r['model']),compact_params(r[pars]),f'{f(r[cv]):.4f} / {f(r[std]):.4f}',*[fmt(r[k]) for k in ['precision','recall','f1','false_positive_rate','roc_auc','accuracy']],f'{f(r["training_seconds"]):.2f}',f'{1000*f(r[timing]):.2f}'])
            table(label,data,[70,86,63,37,37,37,37,37,37,37,42])
        add('Prediction milliseconds are normalized to 10,000 records. FPR and all performance entries are fractions. Fit time is the selected estimator refit, not total search time. UNSW uses five grouped folds; CIC and PhiUSIIL use three stratified folds. Search times remain in the notebook tables; full UNSW candidate results are also saved. A displayed 1.0000 is rounding, not proof of perfect population performance.','caption')
        story.extend([NextPageTemplate('columns'),PageBreak()])
    elif kind=='FIG_BINARY':
        chart(['UNSW','CIC','PhiUSIIL'],[(label,[f(winners[k][metric]) for k in ['unsw','cic','phishing']]) for label,metric in [('F1','f1'),('Recall','recall'),('FPR','false_positive_rate')]],
              'Fig. 2. Test metrics of each training-CV-selected model. High recall can coexist with an operationally costly false-positive rate.')
    elif kind=='MULTICLASS_TABLE':
        data=[['Dataset / strategy','CV macro F1','Test prec.','Test recall','Test F1']]
        for r in mc_unsw:data.append(['UNSW / '+r['strategy'],fmt(r['cv_macro_f1_mean']),fmt(r['test_macro_precision']),fmt(r['test_macro_recall']),fmt(r['test_macro_f1'])])
        for r in mc_cic:data.append(['CIC / '+r['strategy'],fmt(r['cv_macro_f1']),fmt(r['test_macro_precision']),fmt(r['test_macro_recall']),fmt(r['test_macro_f1'])])
        table('TABLE III. MULTICLASS IMBALANCE COMPARISON',data,[80,43,43,43,43])
    elif kind=='ANOMALY_TABLE':
        data=[['Dataset','Precision','Recall','F1','FPR']]
        for label,r in [('UNSW',km_unsw),('CIC',km_cic),('PhiUSIIL',km_phi)]:data.append([label,*[fmt(r[k]) for k in ['precision','recall','f1','false_positive_rate']]])
        table('TABLE V. NORMAL-ONLY K-MEANS TEST RESULTS',data,[52,50,50,50,50])
        table('TABLE VI. NORMAL-FLOW REGRESSION AND RESIDUAL DETECTION',
              [['Model','CV log MAE','Test log MAE','Byte R2','Attack F1']]+[[r['model'],fmt(r['cv_log_mae']),fmt(r['normal_test_mae_log']),fmt(r['normal_test_r2_bytes']),fmt(r['residual_attack_f1'])] for r in reg],[52,50,50,50,50])
    elif kind=='TRANSFER_TABLE':
        data=[['Variant / test','F1','Recall','FPR','AUC']]
        for r in transfer:data.append([('Primary' if r['variant'].startswith('packet') else 'Byte proxy')+' / '+('UNSW' if r['dataset'].startswith('UNSW') else 'CIC'),*[fmt(r[k]) for k in ['f1','recall','false_positive_rate','roc_auc']]])
        table('TABLE VII. FROZEN-MODEL TRANSFER',data,[80,43,43,43,43])
        chart(['Primary','Byte proxy'],[(label,[f(next(r['f1'] for r in transfer if r['variant']==variant and r['dataset'].startswith(prefix))) for variant in ['packet_duration_primary','with_byte_proxies_sensitivity']]) for label,prefix in [('UNSW','UNSW'),('CIC','CIC')]],'Fig. 3. F1 of the same frozen model on source and target tests. Byte-proxy results retain unresolved measurement differences.')
        importance_chart()
    elif kind=='OPERATIONAL_TABLE':
        data=[['Selected model','False alerts/day','Detected attacks/day']]
        for key,label in [('unsw','UNSW'),('cic','CIC')]:data.append([label,f'{9990000*f(winners[key]["false_positive_rate"]):,.0f}',f'{10000*f(winners[key]["recall"]):,.0f}'])
        data.append(['Frozen transfer',f'{9990000*f(target["false_positive_rate"]):,.0f}',f'{10000*f(target["recall"]):,.0f}'])
        table('TABLE X. ILLUSTRATIVE DAILY NETWORK-FLOW ALERT SCENARIO',data,[80,86,86])
    elif kind=='CONTRIBUTIONS':
        add('Author Contributions','sub')
        table('Responsibilities represented by the delivered project',[['Member','Artifacts and responsibilities'],['Yabiel J Vazquez','CIC and phishing experiments, shared repository, cross-dataset experiment, final notebook/report integration.'],['Erick Reyes','UNSW preparation and EDA, classifiers, multiclass strategies, PCA/K-Means, regression, original tests and result handoff.']],[85,167])

def footer(canvas,doc):
    canvas.saveState();canvas.setFont('Times-Roman',8);canvas.drawCentredString(306,35,str(doc.page));canvas.restoreState()
left=45;bottom=54;col=252;gap=18;top=738
first=[Frame(left,top-140,522,140,id='title',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
       Frame(left,bottom,col,top-bottom-150,id='first_left',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
       Frame(left+col+gap,bottom,col,top-bottom-150,id='first_right',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
columns=[Frame(left,bottom,col,top-bottom,id='left',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0),
         Frame(left+col+gap,bottom,col,top-bottom,id='right',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)]
doc=BaseDocTemplate(str(OUT/'Project2_Team2_Report.pdf'),pagesize=(612,792),title=text['title'],author='Yabiel J Vazquez and Erick Reyes')
doc.addPageTemplates([PageTemplate(id='first',frames=first,onPage=footer,autoNextPageTemplate='columns'),PageTemplate(id='columns',frames=columns,onPage=footer),PageTemplate(id='wide',frames=[Frame(left,bottom,522,top-bottom,id='wide',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=footer)])
doc.addPageTemplates([PageTemplate(id='references',frames=columns,onPage=footer)])
add(text['title'],'title');add('Yabiel J Vazquez and Erick Reyes','author');add('Universidad Ana G. Mendez | CPEN 470','author');add('yabiel224@email.uagm.edu | ereyes223@email.uagm.edu','author');story.append(FrameBreak())
add('Abstract - '+text['abstract'],'abstract');add('Index Terms - intrusion detection, phishing, class imbalance, cross-dataset evaluation, reproducibility.','caption')
for section in text['sections']:
    if section.get('heading'):add(section['heading'],'heading')
    if section.get('subheading'):add(section['subheading'],'sub')
    for p in section.get('paragraphs',[]):add(p)
    if section.get('after') and section['after']!='CONTRIBUTIONS':insert(section['after'])
story.append(Spacer(1,8))
add('References','heading')
for ref in text['references']:
    line=f'[{ref["label"]}] '+ref['text']
    story.append(KeepTogether([Paragraph(html.escape(line)+f' <link href="{html.escape(ref["url"],quote=True)}" color="#164b70">Online source</link>.',styles['ref'])]));plain.append(line+' '+ref['url'])
insert('CONTRIBUTIONS')
doc.build(story)
pdf=OUT/'Project2_Team2_Report.pdf'
# Graphics rendering can introduce a default Helvetica resource even when every
# drawn label explicitly selects Times. Resolve it to embedded Times as well.
embedded=PdfWriter(clone_from=pdf)
for page in embedded.pages:
    fonts=page['/Resources']['/Font']
    regular=next(ref for ref in fonts.values() if str(ref.get_object().get('/BaseFont','')).endswith('TimesNewRomanPSMT'))
    for key,ref in list(fonts.items()):
        if str(ref.get_object().get('/BaseFont',''))=='/Helvetica':fonts[key]=regular
temporary=OUT/'report_embedded.tmp.pdf'
with temporary.open('wb') as handle:embedded.write(handle)
temporary.replace(pdf)
reader=PdfReader(pdf)
metadata={'pages':len(reader.pages),'abstract_words':len(substitute(text['abstract']).split()),'body_words':sum(len(substitute(p).split()) for s in text['sections'] for p in s.get('paragraphs',[])),
          'metrics':values,'preview':args.preview,'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
(OUT/'report_build.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
(OUT/'Project2_Team2_Report.txt').write_text('\n\n'.join(plain)+'\n',encoding='utf-8')
print(json.dumps({'pages':metadata['pages'],'abstract_words':metadata['abstract_words'],'body_words':metadata['body_words'],'path':str(pdf)}))
