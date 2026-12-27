"""Dung so tinh_them_kaggle.ipynb: P1-P7 tren du doan da luu, va lap lai P2-P4 cho 5 seed. Can gan Output cua an earlier private notebook."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); doc = lambda *p: open(os.path.join(D, *p), encoding='utf-8').read()
O = ["""# PHAN TICH THEM sau khi da thay ket qua. Rieng tu, CPU, khong mang. Ma do ChatGPT viet tu dac ta.
import os, json, hashlib, subprocess
os.makedirs('/kaggle/temp/tt',exist_ok=True)
%cd /kaggle/temp/tt
T=""" + repr({'tinh_them.py': doc('..', 'tinh_them.py'), 'vo_ho.csv': doc('..', '..', 'vo_ho.csv')}) + """
for k,v in T.items(): open(k,'w',encoding='utf-8',newline='').write(v)
CO={}
for d,_,f in os.walk('/kaggle/input',followlinks=True):
    for x in f:
        if x.startswith('dd_') or x in ('tieng.npz','diem_doan.csv','04_rq1b.json','09_phu_tat_ca.json'): CO[x]=os.path.join(d,x)
print(sorted(CO))
def vao(ten,ho):
    q='/kaggle/temp/tt/'+ten; os.makedirs(q,exist_ok=True)
    for a,b in (('dd_ho.npz',CO[ho]),('dd_boosting.npz',CO['dd_boosting.npz']),('vo_ho.csv',os.path.abspath('vo_ho.csv'))): os.symlink(b,q+'/'+a)
    return q
def chay(ten,ho):
    p=subprocess.run(['python','-u','-X','utf8','tinh_them.py','--vao',vao(ten,ho),'--ra','/kaggle/working/%s.json'%ten],capture_output=True,text=True)
    if p.returncode: print(ten,'LOI',p.stderr[-1500:]); return {}
    return json.loads([x for x in p.stdout.splitlines() if x.startswith('TOM ')][-1][4:])
""", "!python -u -X utf8 tinh_them.py --thu --ra /kaggle/working/thu.json > thu.log 2>&1; echo THU ma thoat $?; tail -c 300 thu.log",
"""r=chay('chinh','dd_ho.npz')
for k,v in r.items(): print('TT',k,json.dumps(v,ensure_ascii=False)[:3000])
print('W3GOC',json.dumps(json.load(open(CO['04_rq1b.json']))['W3']) if '04_rq1b.json' in CO else 'thieu')""",
"""for i in range(1,6):
    if 'dd_ho_seed%d.npz'%i in CO:
        r=chay('seed%d'%i,'dd_ho_seed%d.npz'%i)
        for k in ('P2','P3','P4'): print('SEED',i,k,json.dumps(r.get(k),ensure_ascii=False)[:1200])"""]
md = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'none', 'dataSources': [], 'isGpuEnabled': False, 'isInternetEnabled': False, 'language': 'python', 'sourceType': 'notebook'}}
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, 'tinh_them_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
