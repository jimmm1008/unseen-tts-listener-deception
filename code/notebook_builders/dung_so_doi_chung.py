"""Dung so doi_chung_kaggle.ipynb: P8 (moi phan ung dem mot lan khi tinh trung binh tap hoc) va cac kiem tra tu ban soat ma cua ChatGPT."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); doc = lambda *p: open(os.path.join(D, *p), encoding='utf-8').read()
g = doc('..', 'kiem_doc_lap.py')
cu = "        total_num = num[train].sum(axis=0)\n        total_den = den[train].sum(axis=0)\n"; assert g.count(cu) == 1
moi = """        # P8: moi phan ung hop le truoc mot dong hoc duoc dem DUNG MOT LAN.
        dau = np.zeros(len(self.events) + 1, dtype=np.int64)
        np.add.at(dau, self.starts[train], 1)
        np.add.at(dau, self.rows[train], -1)
        chon = np.cumsum(dau)[:-1] > 0
        chon &= ~(self.fake & np.isin(self.family, list(held)))
        ev = self.events[chon].sum(axis=0).astype(np.float64)
        total_num, total_den = ev[:3], ev[[3, 3, 4]]
"""
m = g.replace(cu, moi); compile(m, 'p8', 'exec')
so = json.load(open(os.path.join(D, 'doc_lap_kaggle.ipynb'), encoding='utf-8')); c0 = ''.join(so['cells'][0]['source'])
a = c0.index('T='); b = c0.index('\nfor k,v in T.items()')
c0 = c0[:a] + 'T=' + repr({'kiem_doc_lap.py': m, 'vao/vo_ho.csv': doc('..', '..', 'vo_ho.csv')}) + c0[b:]
O = [c0.replace('khong sua dong nao', 'da doi DUNG MOT cho: trung binh keo ve (P8, sau khi thay ket qua)'),
"!python -u -X utf8 kiem_doc_lap.py --thu --ra /kaggle/working/thu > thu.log 2>&1; echo THU ma thoat $?; tail -2 thu.log | cut -c1-300",
"!python -u -X utf8 kiem_doc_lap.py --vao vao --ra /kaggle/working/that > that.log 2>&1; echo THAT ma thoat $?; tail -2 that.log | cut -c1-500",
"""import json, numpy as np, pandas as pd, collections
r=json.load(open('/kaggle/working/that/ket_qua.json')); print('TOM', json.dumps({k:r[k] for k in ('dem','AUC_gop','AUC_trung_binh_10_nhom','khoang_95_hieu_AUC_gop','AUC_trong_cung_cong_cu','so_canh_bao_hoi_tu')}))
E=np.load('vao/tieng.npz',allow_pickle=False); k=[str(x) for x in E['k']]; L=np.load('vao/loi.npz',allow_pickle=False)
ch=lambda s:''.join(c for c in s.lower() if c.isalnum()); th=collections.defaultdict(set)
for x in k: th[ch(x.split('/')[-2])].add(x.rsplit('/',1)[0])
print('KIEM14 khoa tieng',len(k),len(set(k)),'| khoa loi',len(L['k']),len(set(map(str,L['k']))) if 'k' in L.files else L.files,'| thu muc trung ten',sum(len(v)>1 for v in th.values()))
p=[os.path.join(d,'vo_du_doan.npz') for d,_,f in os.walk('/kaggle/input',followlinks=True) if 'vo_du_doan.npz' in f]
if p:
    z=np.load(p[0],allow_pickle=False); print('KIEM10',{c:(round(float(z[c].min()),4),round(float(z[c].max()),4)) for c in z.files if z[c].dtype.kind=='f'})
    t=collections.Counter(zip(map(str,z['G']),map(str,z['A']),map(str,z['y']))); print('KIEM11 khoa (nguoi,cong cu,nhan) lap',sum(v>1 for v in t.values()),'cot',z.files)
else: print('KIEM10 khong co vo_du_doan.npz')
for goc,ds,_ in os.walk('/kaggle/input',followlinks=True):
    for f in _:
        if f.startswith('dd_'):
            q=np.load(os.path.join(goc,f),allow_pickle=False); print('KIEM7',f,{c:int((abs(q[c])>=9.2102).sum()) for c in q.files if c.startswith('m_')})"""]
md = dict(so['metadata']); md['kaggle'] = dict(md['kaggle'], dataSources=[])
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, 'doi_chung_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
