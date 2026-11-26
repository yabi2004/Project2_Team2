"""Execute the added self-contained baseline cell without refitting frozen models."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
ROOT=Path(__file__).resolve().parents[1]
os.environ['IPYTHONDIR']=str(ROOT/'.jupyter/ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.jupyter/runtime')
p=ROOT/'notebooks/Project2_CrossDataset.ipynb'
n=nbformat.read(p,as_version=4)
index=next(i for i,c in enumerate(n.cells) if c.cell_type=='code' and 'baseline_rows = []' in c.source)
client=NotebookClient(n,kernel_name='python3',timeout=120,resources={'metadata':{'path':str(ROOT)}})
with client.setup_kernel():
    client.execute_cell(n.cells[index],index)
nbformat.write(n,p)
html,_=HTMLExporter().from_notebook_node(n)
p.with_suffix('.html').write_text(html,encoding='utf-8')
print('Baseline cell executed and notebook export updated.')
