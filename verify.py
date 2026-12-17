"""Выполнить ячейки Jupyter и проверить состояние виджетов без браузера."""
import os,sys,nbformat
from nbclient import NotebookClient
if 'cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']=''
book=nbformat.read('Visual_Search_08.ipynb',4)
if 'train' in sys.argv:book.cells[1].source=book.cells[1].source.replace("DEMO_ONLY = True","DEMO_ONLY = False")
book.cells.append(nbformat.v4.new_code_cell("""kind,sku,hide,presets=controls
assert hide.value and kind.value is None and len(sku.options)==317 and sku.value==EXAMPLES[0]
for k,n in [('TABLE',126),('LAMP',41),('CHAIR',150)]:
    kind.value=k
    assert len(sku.options)==n
hide.value=False
for k in [HARD,*EXAMPLES]:
    presets.value=k
    assert sku.value==k and kind.value is None
hide.value=True
assert report['cnn']['all']['n']==317
if DEMO_ONLY:
    assert report['cnn']['all']['hits']==242
    assert direct is not None and direct['cnn']['close']==13
print('OK',DEVICE,report['cnn']['all'],report['cnn']['analogs'])"""))
NotebookClient(book,timeout=500,kernel_name="python3").execute()
for cell in book.cells:
    for output in cell.get("outputs",[]):
        if output.output_type=="error":raise RuntimeError(output)
print(book.cells[-1].outputs[-1].text)
