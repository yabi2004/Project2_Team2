"""Verify added manuscript calculations against saved experimental evidence."""
import csv
import hashlib
import json
import re
from pathlib import Path
from scipy.stats import binomtest
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
analysis=json.loads((ROOT/'report/research_analysis.json').read_text())
checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name)
for relative,digest in analysis['input_sha256'].items():
    check(relative+' hash',hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==digest)
for row in analysis['confusion_and_intervals']:
    for metric,k,n in [('recall',row['tp'],row['tp']+row['fn']),('fpr',row['fp'],row['fp']+row['tn'])]:
        ci=binomtest(k,n).proportion_ci(confidence_level=.95,method='wilson')
        check(row['label']+' '+metric+' independent Wilson',max(abs(ci.low-row[metric+'_ci'][0]),abs(ci.high-row[metric+'_ci'][1]))<1e-12)
v=analysis['prevalence_sensitivity']
source=analysis['confusion_and_intervals'][3]
p=v['target_prevalence'];tp=p*source['recall'];fp=(1-p)*source['fpr'];fn=p*(1-source['recall'])
check('standardized F1 reconstructed',abs(2*tp/(2*tp+fp+fn)-v['source_rates_target_prevalence_f1'])<1e-12)
check('sequential accounting adds to total',abs(v['prevalence_component']+v['remaining_component']-(v['source_observed_f1']-v['target_observed_f1']))<1e-12)
text=json.loads((ROOT/'report/report_text.json').read_text(encoding='utf-8'))
old=json.loads((ROOT/'report/fallback_before_research_revision/report_text.json').read_text(encoding='utf-8'))
check('report abstract unchanged',text['abstract']==old['abstract'])
refs=[r['label'] for r in text['references']];seen=[]
for section in text['sections']:
    for para in section.get('paragraphs',[]):
        for label in re.findall(r'\[(\d+)\]',para):
            if label not in seen:seen.append(label)
check('IEEE reference order',refs==seen==[str(i) for i in range(1,15)])
pdf=PdfReader(ROOT/'report/Project2_Team2_Report.pdf')
check('IEEE page limit',8<=len(pdf.pages)<=12)
full='\n'.join(p.extract_text() for p in pdf.pages)
check('no missing-glyph boxes or unresolved placeholders',not any(x in full for x in ['\u25a0','{{','TODO','\ufffd']))
check('all key numeric statements present',all(x in full for x in ['0.4841','35.02','23.47','54,378','26,970','0.01111%']))
check('five numbered figures',all('Fig. '+str(i)+'.' in full for i in range(1,6)))
for number in ['I','II','III','IV','V','VI','VII','VIII','IX','X']:
    check('Table '+number+' present','TABLE '+number+'.' in full)
check('contributions end report','Erick Reyes' in pdf.pages[-1].extract_text())
build=json.loads((ROOT/'report/report_build.json').read_text())
check('metadata matches final PDF',len(pdf.pages)==build['pages'] and hashlib.sha256((ROOT/'report/Project2_Team2_Report.pdf').read_bytes()).hexdigest()==build['pdf_sha256'])
result={'passed_checks':len(checks),'pages':len(pdf.pages),'checks':checks,
        'scope':'Post-hoc calculations, source integrity, references, preserved abstract, and PDF structure. Visual review recorded separately.'}
(ROOT/'docs/verification/research_report_checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'passed_checks':len(checks),'pages':len(pdf.pages)},indent=2))
