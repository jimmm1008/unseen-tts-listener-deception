"""Dung 2 so: thu_ma_kaggle.ipynb (chi du lieu GIA, khong mang, khong token) va phan_tich_kaggle.ipynb (chay that sau khi doc log V2)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); doc = lambda *p: open(os.path.join(D, *p), encoding='utf-8').read()
T = {'phan_tich.py': doc('..', 'phan_tich.py'), 'trich_diem.py': doc('..', 'trich_diem.py'), 'kiem_thu.py': doc('..', 'kiem_thu.py'), 've_hinh.py': doc('..', 've_hinh.py'), 'vo_ho.csv': doc('..', '..', 'vo_ho.csv'), 'vo_p04.py': doc('..', 'vo_p04.py')}
GHI = "import os\nos.makedirs('/kaggle/temp/vo',exist_ok=True)\n%cd /kaggle/temp/vo\nT=" + "{\n" + ",\n".join('%r:%r' % x for x in T.items()) + "}\nfor k,v in T.items(): open(k,'w',encoding='utf-8',newline='').write(v)\nprint({k:len(v) for k,v in T.items()})\n"
SHA = "!sha256sum *.py *.csv; nproc; free -g | head -2; python -c \"import sklearn,statsmodels,scipy,numpy;print('sklearn',sklearn.__version__,'statsmodels',statsmodels.__version__,'scipy',scipy.__version__,'numpy',numpy.__version__)\""
def so(ten, O, net, nguon=()):
    o = [dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O]
    md = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'kaggle': {'accelerator': 'none', 'dataSources': [{'sourceId': i, 'sourceType': 'kernelVersion'} for i in nguon], 'isGpuEnabled': False, 'isInternetEnabled': net, 'language': 'python', 'sourceType': 'notebook'}}
    json.dump(dict(cells=o, metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, ten), 'w', encoding='utf-8'), ensure_ascii=False); print(ten, len(json.dumps(o)))
so('thu_ma_kaggle.ipynb', ["# THU MA bang du lieu GIA. Khong co so that nao. Rieng tu, khong mang, khong token.\n" + GHI, SHA] + ["!timeout 5400 python -u -X utf8 kiem_thu.py %s 2>&1 | tee -a /kaggle/working/kiem_thu.log" % i for i in ('1', '3', '6', '7', '4', '5')], False)
so('phan_tich_kaggle.ipynb', ["""# CHAY THAT. Rieng tu. Gan Output cua V2 (tieng.npz, vo_du_doan.npz) va cua phan cham diem (loi.npz, diem_doan.csv, nhung_moi.npz...).
# Chi doi thanh True SAU khi da doc cac dong muc 5 trong nhat ky V2 va ghi vao bien ban khoa.
DA_KIEM_LOG=True   # nhat ky V2 da kiem 26/12, dat 5/5, xem 05_khoa_VO.md
""" + GHI, SHA, """import subprocess, urllib.request, hashlib
b=urllib.request.urlopen('https://huggingface.co/datasets/mueller91/human-perception-audio-deepfake-2026/resolve/5b8c87d214b883ccd6df98e7516bcae6d5b2e539/data.csv',timeout=120).read()   # du lieu goc, ban ghim, khong can token
assert hashlib.sha256(b).hexdigest()=='e814ebab83baf731c53e3f91a05edaa496cefab388ba760dcf8a7ac3104247de', 'data.csv khac ban ghim'
open('/kaggle/temp/vo/data.csv','wb').write(b)
VAO=[d for d,_,f in os.walk('/kaggle/input',followlinks=True) if any(x.endswith(('.npz','.csv')) for x in f)]+['/kaggle/temp/vo']; print(VAO)
co={f for v in VAO for f in os.listdir(v)}; thieu=[f for f in ('data.csv','tieng.npz','vo_du_doan.npz','loi.npz') if f not in co]; print('THIEU TEP:',thieu)
LENH=['python','-u','phan_tich.py','--vao',*VAO,'--ra','/kaggle/working/lan1']+(['--da_kiem_log'] if DA_KIEM_LOG else [])
if not thieu:
    with open('/kaggle/working/phan_tich.log','a') as f:
        p=subprocess.Popen(LENH,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for d in p.stdout: print(d,end=''); f.write(d)
    print('ma thoat',p.wait())
"""], True, (388520306,))   # loi.npz; gan tay them bo du lieu rieng tu "vo v2 dac trung rieng tu"
