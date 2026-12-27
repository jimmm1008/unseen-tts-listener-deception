"""Dung so phep3_kaggle.ipynb: phep 3, RQ2(b), 5 seed co N5/N6 (ma da khoa, khong sua) va in cac bang tong hop da co tu lan chay truoc.
Can gan: bo rieng tu V2 (tieng.npz, vo_du_doan.npz), tep diem (loi.npz, diem_doan.csv), Output cua an earlier private notebook.
KHONG gan nhung_moi.npz: 3.004 doan de danh chi duoc cham mot lan khi da du diem."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phan_tich_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
i = S[2].index('VAO=['); dau = S[2][:i]
chinh = dau + """import csv, numpy as np
V='/kaggle/temp/vo/vao3'; os.makedirs(V,exist_ok=True); CO={}
for d,_,f in os.walk('/kaggle/input',followlinks=True):
    for x in f: CO.setdefault(x,[]).append(os.path.join(d,x))
for x in ('tieng.npz','vo_du_doan.npz','loi.npz','diem_doan.csv'):
    print(x,CO.get(x)); os.path.exists(V+'/'+x) or os.symlink(CO[x][0],V+'/'+x)
k={str(x) for x in np.load(V+'/tieng.npz')['k']}; h=list(csv.DictReader(open(V+'/diem_doan.csv',encoding='utf-8-sig'))); q=[r for r in h if r['k'] in k]
so_=lambda c: sum(r[c] not in ('','nan') for r in q)
print('PHU diem: doan V2',len(k),'| co dong',len(q),'| khoa khac nhau',len({r['k'] for r in q}),'| co mos',so_('mos'),'| co may do',so_('do'),'| trang thai',{t:sum(r['trang_thai']==t for r in q) for t in {r['trang_thai'] for r in q}})
"""
chay = """LENH=['python','-u','phan_tich.py','--vao',V,'/kaggle/temp/vo','--ra','/kaggle/working/lan2','--da_kiem_log','--viec','kiem','phep3','rq2','seed']
with open('/kaggle/working/phep3.log','a') as f:
    p=subprocess.Popen(LENH,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for d in p.stdout: print(d,end=''); f.write(d)
print('ma thoat',p.wait())
r=json.load(open('/kaggle/working/lan2/05_phep_3.json')); print('PHEP3',json.dumps(r)) if 'json' in globals() else None"""
chay = 'import json\n' + chay
bang = """import collections
for t in ('chi_so_v2.csv','bang_3_mo_hinh.csv','bang_1_du_lieu.csv'):
    for p in CO.get(t,[])[:1]: print('BANG',t); print(open(p,encoding='utf-8').read()[:3500])
for p in CO.get('cau_hinh_ho.csv',[])[:1]:
    c=collections.defaultdict(list)
    for r in csv.DictReader(open(p,encoding='utf-8')): c[r['mo_hinh']].append(r['cau_hinh'])
    print('CAUHINH',dict(c))"""
md = so['metadata']; md['kaggle'] = dict(md['kaggle'], dataSources=[])
O = [S[0], S[1], chinh, bang, chay]
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=md, nbformat=4, nbformat_minor=4), open(os.path.join(D, 'phep3_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
