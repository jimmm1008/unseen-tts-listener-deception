"""P12: mo ta tu dong 40 doan loi (khong phai nguoi nghe) va doi chieu G2, G4. Khong sua phan_tich.py."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
ma = r'''import sys, json, numpy as np, phan_tich as P
TEN = ['UTMOS', 'may do', 'F0 trung vi', 'F0 do lech', 'ti le huu thanh', 'do lech nang luong', 'ti le lang', 'quang lang moi giay', 'trong tam pho', 'trong tam pho do lech', 'cat pho 95', 'do phang pho', 'nang luong tren 4 kHz', 'tan so goc']
def delta(a, b): return float(np.sign(a[:, None] - b[None]).mean())
def moi(s):
    d, T, giu = s.d2, s.T, {}
    cu = s.csv; s.csv = lambda ten, H: giu.__setitem__(ten, H) or cu(ten, H); s.loi(); s.csv = cu
    H = giu['loi_40_doan_DAP_AN']; ix = {str(k): i for k, i in s.ix.items()}
    X = np.column_stack([T['mos'], T['do'], T['tc']]).astype(float)
    n = {k: sum(h['kieu'] == k for h in H) for k in {h['kieu'] for h in H}}; print('P12 SO DOAN', len(H), n, 'cong cu', len({h['cong_cu'] for h in H}), 'nguoi nghe', sorted(h['so_nguoi_nghe'] for h in H), flush=True)
    A = np.array([ix[h['duong_dan']] for h in H if h['kieu'].startswith('diem cao')]); B = np.array([ix[h['duong_dan']] for h in H if h['kieu'].startswith('diem thap')])
    r = np.random.default_rng(0); R = []
    for j, t in enumerate(TEN):
        a, b = X[A, j], X[B, j]; a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 5 or len(b) < 5 or len(set(np.r_[a, b])) < 2: print('P12 BO', t, len(a), len(b)); continue
        g = np.sign(np.r_[a, b][:, None] - np.r_[a, b][None]); w = len(a); q = delta(a, b); m = 0
        for _ in range(10000): o = r.permutation(len(g)); m += abs(g[np.ix_(o[:w], o[w:])].mean()) >= abs(q) - 1e-12
        R.append([t, len(a), len(b), float(np.median(a)), float(np.median(b)), q, (m + 1) / 10001])
    o = np.argsort([x[6] for x in R]); cao = 0
    for i, k in enumerate(o): cao = max(cao, min(1, (len(R) - i) * R[k][6])); R[k].append(cao)
    for x in R: print('P12 A40', json.dumps(x), flush=True)
    O, F = s.cv('ho', d, ['N2', 'N4']); p = P.ep(O['N4']); u, i, c = np.unique(d['seg'], return_index=True, return_inverse=True); k = np.bincount(c); pp, yy = np.bincount(c, p) / k, np.bincount(c, d['y']) / k
    lo, hi = np.percentile(pp, [25, 75]); a, b = (pp >= hi) & (yy == 0), (pp <= lo) & (yy == 1); cc = d['A'][i]; U = np.unique(cc[a | b]); print('P12 TAP LON', int(a.sum()), int(b.sum()), 'cong cu', len(U), flush=True)
    ai, bi = np.where(a)[0], np.where(b)[0]; ca, cb = np.searchsorted(U, cc[ai]), np.searchsorted(U, cc[bi])
    for j, t in enumerate(TEN):
        x, z = X[u[ai], j], X[u[bi], j]; fa, fb = np.isfinite(x), np.isfinite(z); M = np.zeros((len(U), len(U))); Na, Nb = np.bincount(ca[fa], minlength=len(U)), np.bincount(cb[fb], minlength=len(U))
        g = np.sign(x[fa][:, None] - z[fb][None]); t1 = np.zeros((len(U), g.shape[1])); np.add.at(t1, ca[fa], g); np.add.at(M.T, cb[fb], t1.T)
        L = []
        for _ in range(1000):
            w = np.bincount(r.integers(0, len(U), len(U)), minlength=len(U)); e = (w @ Na) * (w @ Nb)
            if e: L.append(w @ M @ w / e)
        print('P12 LON', json.dumps([t, float(np.median(x[fa])), float(np.median(z[fb])), float(g.mean()), *map(float, np.percentile(L, [2.5, 97.5]))]), flush=True)
    G, F = s.cv('boosting', d, ['G2', 'G4'], ban_do=s.ban_do)
    for t in ('G2', 'G4'): print('P12 CHISO', t, json.dumps(P.chi_so(d['y'], G[t], F, d['A']), default=float), flush=True)
P.Lan.rq2 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/temp/vo/lan12', '--da_kiem_log', '--viec', 'kiem', 'rq2']
P.main()
'''
compile(ma, 'p12', 'exec')
chay = "open('/kaggle/temp/vo/chay_p12.py','w').write(" + repr(ma) + ")\np=subprocess.Popen(['python','-u','chay_p12.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')\nfor d in p.stdout: print(d[:3000].rstrip())\nprint('ma thoat',p.wait())"
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'p12_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
