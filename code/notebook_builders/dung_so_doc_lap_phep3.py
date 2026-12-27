"""Dung so doc_lap_phep3_kaggle.ipynb: chay ma tinh lai phep 3 do ChatGPT viet tu dac ta (khong thay ma goc)."""
import json, os, re, hashlib
D = os.path.dirname(os.path.abspath(__file__)); doc = lambda *p: open(os.path.join(D, *p), encoding='utf-8').read()
M = doc('..', 'kiem_doc_lap_phep3.py')
compile(M, 'kiem_doc_lap_phep3.py', 'exec'); open(os.path.join(D, '..', 'kiem_doc_lap_phep3.py'), 'w', encoding='utf-8', newline='\n').write(M); print('sha', hashlib.sha256(M.encode()).hexdigest()[:16])
O = ["""# KIEM DOC LAP phep 3. Rieng tu, CPU. Ma do ChatGPT viet tu dac ta, khong sua dong nao.
import os, hashlib, urllib.request, subprocess
os.makedirs('/kaggle/temp/kd/vao',exist_ok=True)
%cd /kaggle/temp/kd
T=""" + repr({'kiem_doc_lap_phep3.py': M, 'vao/vo_ho.csv': doc('..', '..', 'vo_ho.csv')}) + """
for k,v in T.items(): open(k,'w',encoding='utf-8',newline='').write(v)
print('sha ma', hashlib.sha256(open('kiem_doc_lap_phep3.py','rb').read()).hexdigest()[:16])
b=urllib.request.urlopen('https://huggingface.co/datasets/mueller91/human-perception-audio-deepfake-2026/resolve/5b8c87d214b883ccd6df98e7516bcae6d5b2e539/data.csv',timeout=120).read()
assert hashlib.sha256(b).hexdigest()=='e814ebab83baf731c53e3f91a05edaa496cefab388ba760dcf8a7ac3104247de', 'data.csv khac ban ghim'
open('vao/data.csv','wb').write(b)
for t in ('tieng.npz','loi.npz','diem_doan.csv'):
    p=[os.path.join(d,t) for d,_,f in os.walk('/kaggle/input',followlinks=True) if t in f]; print(t,len(p)); os.symlink(p[0],'vao/'+t)
""",
"!python -u -X utf8 kiem_doc_lap_phep3.py --thu --ra /kaggle/working/thu > thu.log 2>&1; echo THU ma thoat $?; tail -3 thu.log",
"!python -u -X utf8 kiem_doc_lap_phep3.py --vao vao --ra /kaggle/working/that 2>&1 | grep -v '^  *\\\"ho_thu\\|^  *\\\"tts_\\|^  *0\\.'",
"!ls -la /kaggle/working/that"]
md = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'none', 'dataSources': [], 'isGpuEnabled': False, 'isInternetEnabled': True, 'language': 'python', 'sourceType': 'notebook'}}
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, 'doc_lap_phep3_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
