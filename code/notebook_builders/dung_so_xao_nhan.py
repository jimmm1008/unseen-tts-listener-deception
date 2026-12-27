"""P10 (HAU NGHIEM): xao nhan 3 lan cho N2, N4 voi WavLM that; va ti le luot thu cua V2 co ho con trong tap hoc. Khong sua phan_tich.py."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
chay = """open('/kaggle/temp/vo/chay_p10.py','w').write('''import sys, json, numpy as np, phan_tich as P
def moi(s):
    d = s.dv2; f = P.chia(np.unique(d['A']), P.CFG['nhom'], 0); F = np.array([f[a] for a in d['A']])
    c = np.zeros(len(F), bool)
    for k in set(F): c[F == k] = np.isin(d['H'][F == k], np.unique(d['H'][F != k]))
    print('P10 HO_CON_TRONG_HOC', len(c), round(float(c.mean()), 5), flush=True)
    for r in (1, 2, 3):
        q = dict(s.d2); q['y'] = np.random.default_rng(r).permutation(s.d2['y']); R = P.chay(s.may, q, ['N2', 'N4'], ban_do=s.ban_do, noi=lambda *a, **k: None)
        print('P10 XAO', r, json.dumps({n: round(float(P.auc(q['y'], v)), 5) for n, v in R['O'].items()}), flush=True)
P.Lan.rq2 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/working/lan10', '--da_kiem_log', '--viec', 'kiem', 'rq2']
P.main()
''')
p=subprocess.Popen(['python','-u','chay_p10.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')
for d in p.stdout: print(d[:600].rstrip())
print('ma thoat',p.wait())"""
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'xao_nhan_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
