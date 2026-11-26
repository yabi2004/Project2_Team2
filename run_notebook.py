"""Execute the actual notebook using Anaconda's Jupyter kernel, saving each cell."""
import os
import sys
from pathlib import Path
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).parent.resolve()
(root/'.jupyter'/'ipython').mkdir(parents=True,exist_ok=True)
(root/'.jupyter'/'runtime').mkdir(parents=True,exist_ok=True)
os.environ['IPYTHONDIR']=str(root/'.jupyter'/'ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'.jupyter'/'runtime')
os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
path=root/(sys.argv[1] if len(sys.argv)>1 else 'notebooks/Project2_CICIDS2017.ipynb')
if not path.exists() and path.parent == root:
    path = root / 'notebooks' / path.name
nb=nbformat.read(path,as_version=4)
for cell in nb.cells:
    if cell.cell_type=='code':
        cell.outputs=[]
        cell.execution_count=None
        cell.metadata.pop('execution',None)
if path.name=='Project2_Team2.ipynb':
    (root/'results/final/completion.json').unlink(missing_ok=True)
nbformat.write(nb,path)
client=NotebookClient(nb,timeout=7200,kernel_name='python3',resources={'metadata':{'path':str(root)}})
try:
    with client.setup_kernel():
        for i,cell in enumerate(nb.cells):
            print(f'Cell {i+1}/{len(nb.cells)}: {cell.source[:75].replace(chr(10)," ")}',flush=True)
            client.execute_cell(cell,i)
            nbformat.write(nb,path)
finally:
    nbformat.write(nb,path)
html,_=HTMLExporter().from_notebook_node(nb)
path.with_suffix('.html').write_text(html,encoding='utf-8')
print('Notebook execution and HTML export complete.',flush=True)
