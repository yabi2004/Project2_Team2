"""Refresh the results summary and HTML after successful notebook execution."""
import ast
import hashlib
import json
from pathlib import Path
import nbformat
import pandas as pd
from nbconvert import HTMLExporter

ROOT=Path(__file__).resolve().parents[1]
final=ROOT/'results/final'
completion=json.loads((final/'completion.json').read_text())
path=ROOT/'notebooks/Project2_Team2.ipynb'
n=nbformat.read(path,as_version=4)
code=[c for c in n.cells if c.cell_type=='code']
assert [c.execution_count for c in code]==list(range(1,len(code)+1))
assert not any(o.output_type=='error' for c in code for o in c.outputs)
code_before=hashlib.sha256('\n'.join(c.source for c in code).encode()).hexdigest()
table=pd.read_csv(final/'all_binary_models.csv')
winners={name:part.sort_values('cv_f1_mean',ascending=False).iloc[0] for name,part in table.groupby('dataset')}
transfer=pd.read_csv(final/'transfer/comparison.csv')
primary=transfer[transfer.variant.eq('packet_duration_primary')]
source=primary[primary.dataset.str.startswith('UNSW')].iloc[0]
target=primary[primary.dataset.str.startswith('CIC')].iloc[0]
n.cells[0].source=f'''# 1. Machine Learning in Cybersecurity
## Intrusion detection, phishing detection and cross-network transfer
**Team 2: Yabiel J Vazquez and Erick Reyes**

This project compares 24 binary dataset/model combinations (including three neural architectures), multiclass imbalance treatments and normal-only anomaly detectors across UNSW-NB15, CIC-IDS2017 and PhiUSIIL. Training-CV-selected models obtain held-out F1 scores of {winners['UNSW-NB15'].f1:.4f}, {winners['CIC-IDS2017'].f1:.4f} and {winners['PhiUSIIL'].f1:.4f}, respectively. The primary shared-feature Random Forest falls from {source.f1:.4f} on UNSW to {target.f1:.4f} on CIC, where its false-positive rate is {target.false_positive_rate:.1%}. Rare attack categories remain difficult, and phishing feature diagnostics qualify the near-perfect scores. These results support within-dataset comparisons but do not establish reliable detection on a new network.'''
# Use the maintained contribution/reference text without rebuilding executed cells.
tree=ast.parse((ROOT/'scripts/build_final_notebook.py').read_text(encoding='utf-8'))
markdown=[node for node in tree.body if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='md']
n.cells[-1].source=ast.literal_eval(markdown[-1].value.args[0])
for c in n.cells:
    if c.cell_type=='markdown' and c.source.startswith('### Which models detect attacks'):
        c.source=c.source.replace('The following scenario assumes 10 million flows per day and 0.1% attacks; it is an illustration, not a forecast or a universal security-operations threshold.',
            'The network rows assume 10 million flows per day and 0.1% attacks. The phishing row is a separate illustration with 10 million URL observations per day and 0.1% phishing; a URL is not a network flow. These are scenarios, not forecasts or universal security-operations thresholds.')
scenario=pd.read_csv(final/'operational_scenario.csv').rename(columns={'assumed_daily_flows':'assumed_daily_records'})
scenario['record_unit']=scenario.dataset.map(lambda name:'URL' if name=='PhiUSIIL' else 'flow')
scenario.to_csv(final/'operational_scenario.csv',index=False)
code_after=hashlib.sha256('\n'.join(c.source for c in n.cells if c.cell_type=='code').encode()).hexdigest()
assert code_before==code_after
nbformat.validate(n)
nbformat.write(n,path)
html,_=HTMLExporter().from_notebook_node(n)
path.with_suffix('.html').write_text(html,encoding='utf-8')
print(json.dumps({'code_cells_unchanged':True,'code_sha256':code_after,'html':str(path.with_suffix('.html'))}))
