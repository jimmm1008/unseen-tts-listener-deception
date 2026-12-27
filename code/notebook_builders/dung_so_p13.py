"""P13: kiem do vung cua N4-N2 (hau nghiem, theo p10). Khong sua phan_tich.py. Chi in so tong hop."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
ma = r'''import sys, json, numpy as np, phan_tich as P
def moi(s):
    d = s.d2; y, A, H = d['y'], d['A'], d['H']; O, F = s.cv('ho', d, ['N2', 'N4']); hoi = s.hai(d); a, b = P.AUC(y, O['N4']), P.AUC(y, O['N2'])
    def noi(t, x): print('P13', t, json.dumps(x, default=float), flush=True)
    noi('KIEM', [len(y), a(), b(), a() - b(), len(set(H)), len(set(A))])
    nen = np.zeros(len(y))
    for k in np.unique(F): nen[F == k] = y[~np.isin(H, np.unique(H[F == k])) & ~np.isin(d['F'], np.unique(d['F'][F == k]))].mean()
    noi('NEN', dict(Brier=((nen - y) ** 2).mean(), log_loss=-(y * np.log(nen) + (1 - y) * np.log(1 - nen)).mean(), AUC=P.auc(y, P.lo(nen)), nho=nen.min(), lon=nen.max()))
    h = P.ma(H); n = np.bincount(h); g = 1 / n[h]
    noi('HO_BANG_NHAU', dict(N4=a(g), N2=b(g), chenh=a(g) - b(g), **P.khoang(lambda w: a(w * g) - b(w * g), *hoi)))
    U = np.unique(H); L = sorted((float(a((H != u) * 1.) - b((H != u) * 1.)), str(u), int((H == u).sum())) for u in U); noi('BO_TUNG_HO', dict(nho=L[:3], lon=L[-3:]))
    K = [(np.where(F == k)[0]) for k in np.unique(F)]; M = [(i, P.AUC(y[i], O['N4'][i]), P.AUC(y[i], O['N2'][i])) for i in K]
    f = lambda w: float(np.nanmean([p(w[i]) - q(w[i]) for i, p, q in M])); e = np.ones(len(y)); noi('TUNG_NHOM', dict(chenh=f(e), tung=[p() - q() for i, p, q in M], **P.khoang(f, *hoi)))
    V, (th, p4, p2) = P.cong_cu(A, y, P.ep(O['N4']), P.ep(O['N2'])); hv = np.array([H[A == u][0] for u in V]); o = {}
    for ten, nh in (('cong_cu', V), ('ho', hv)):
        c = P.ma(nh); ix = [np.where(c == k)[0] for k in range(c.max() + 1)]; r = np.random.default_rng(0); q = []
        for _ in range(2000): j = np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]); q.append(P.spearman(th[j], p4[j]) - P.spearman(th[j], p2[j]))
        o[ten] = [float(z) for z in np.nanpercentile(q, [2.5, 97.5])]
    noi('SPEARMAN', dict(so=len(V), N4=P.spearman(th, p4), N2=P.spearman(th, p2), khoang=o))
    noi('HINH', [[round(float(x), 4) for x in z] + [int((A == u).sum())] for u, *z in zip(V, th, p4, p2)])
P.Lan.rq2 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/temp/vo/lan13', '--da_kiem_log', '--viec', 'kiem', 'rq2']
P.main()
'''
compile(ma, 'p13', 'exec')
chay = "open('/kaggle/temp/vo/chay_p13.py','w').write(" + repr(ma) + ")\np=subprocess.Popen(['python','-u','chay_p13.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')\nfor d in p.stdout: print(d[:4000].rstrip())\nprint('ma thoat',p.wait())"
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'p13_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
