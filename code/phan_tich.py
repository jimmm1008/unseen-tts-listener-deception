"""phan_tich.py - chay dung 05_ke_hoach_VO.md (ban khoa 1.0) tren dac trung da trich. Khong dung mang, khong can tep tieng.

Vao : data.csv, vo_ho.csv, tieng.npz va vo_du_doan.npz (cua V2), loi.npz, [diem_doan.csv], [nhung_moi.npz] (cua trich_diem.py)
Ra  : <ra>/*.json, bang_*.csv, dd_*.npz (du doan theo luot: GIU RIENG, khong dang)
Chay: python phan_tich.py --vao THU_MUC_1 THU_MUC_2 --ra ket_qua/lan1 --da_kiem_log
Moi cach hieu ke hoach: GHI_CHU.md. Ma so trong ngoac [Gx] tro toi dong tuong ung o do.
"""
import argparse, collections as co, csv, hashlib, json, os, platform, re, sys, time, warnings
import numpy as np

SHA_DATA = 'e814ebab83baf731c53e3f91a05edaa496cefab388ba760dcf8a7ac3104247de'
SHA_HO = 'dcc399f6c893b188df3593104f4fcb8276363fcdcc1b9594eacf8e5cc46d90c4'
CS = [.0003, .001, .003, .01, .03, .1]                                   # muc 8
GB = [dict(max_leaf_nodes=l, learning_rate=r) for l in (4, 8, 16) for r in (.03, .1)]
CFG = dict(nhom=10, trong=4, am=128, loi=32, nen=.43, keo=3., lan=2000, lan_v2=1000, doan_v2=12416)
HO_NGOAI = {'dev01-xttsv2-full': 'tts_models_multilingual_multi-dataset_xtts_v2', 'dev01-ljjets-full': 'tts_models_en_ljspeech_vits'}   # [G4] cung ho voi; chi dung khi tinh lich su

M2 = ['quen_M', 'dai', 'chu', 'loi']
N2 = ['quen_N', 'dai', 'chu', 'loi']
MH = {  # ten mo hinh -> (loai, cac khoi dau vao)
    'M1': ('lr', ['quen_M']), 'M2': ('lr', M2), 'M3': ('lr', ['am']), 'M4': ('lr', M2 + ['am']),
    'N2': ('lr', N2), 'N4': ('lr', N2 + ['am']),
    'N2T': ('lr', N2 + ['loi_manh']), 'N2T+am': ('lr', N2 + ['loi_manh', 'am']),
    'N5': ('lr', N2 + ['mos', 'do']), 'N6': ('lr', N2 + ['mos', 'do', 'am']),
    'N7': ('lr', N2 + ['tc']), 'G2': ('gb', N2), 'G4': ('gb', N2 + ['am']),
    'biet_cong_cu': ('lr', N2 + ['biet']),
    'A1_moc': ('lr', N2[1:]), 'A1_am': ('lr', N2[1:] + ['am']),
    'A2_moc': ('lr', ['quen_N', 'dai']), 'A2_am': ('lr', ['quen_N', 'dai', 'am']),
    'A3_32': ('lr', N2 + ['am32']), 'A3_64': ('lr', N2 + ['am64']),
    'A4_moc': ('lr', N2 + ['sr']), 'A4_am': ('lr', N2 + ['sr', 'am']),
    'A5_mos': ('lr', N2 + ['mos']), 'A5_do': ('lr', N2 + ['do']),
    'D6_moc': ('ridge', ['dai', 'chu', 'loi']), 'D6_am': ('ridge', ['dai', 'chu', 'loi', 'am']),
}
lo = lambda p: np.log(p / (1 - p))
ep = lambda s: 1 / (1 + np.exp(-s))
ch = lambda x: re.sub('[^a-z0-9]', '', x.lower())
sach = lambda f: re.sub(r'_\d+(_\w+)?_f\d+\.wav$', '', f)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ------------------------------------------------------------------ chi so va khoang tin cay
class AUC:
    """AUC co trong so, xu ly hang bang nhau; xep san mot lan de lay mau lai nhanh."""
    def __init__(s, y, d):
        s.o = np.argsort(d, kind='stable'); s.y = np.asarray(y)[s.o] == 1
        z = np.asarray(d)[s.o]; s.b = np.r_[0, np.where(z[1:] != z[:-1])[0] + 1]

    def cap(s, w=None):
        w = np.ones(len(s.o)) if w is None else np.asarray(w, float)[s.o]
        p, n = np.add.reduceat(w * s.y, s.b), np.add.reduceat(w * ~s.y, s.b)
        return (p * (np.cumsum(n) - n / 2)).sum(), p.sum() * n.sum()

    def __call__(s, w=None):
        a, b = s.cap(w); return a / b if b > 0 else np.nan


auc = lambda y, d, w=None: AUC(y, d)(w)


def hang(v):
    _, i, c = np.unique(v, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[i]


def spearman(a, b):
    if len(a) < 3: return np.nan
    a, b = hang(a), hang(b); return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan


def kendall_b(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); i = np.triu_indices(len(a), 1)
    x, y = np.sign(a[:, None] - a)[i], np.sign(b[:, None] - b)[i]
    m = np.sqrt((x != 0).sum() * float((y != 0).sum())); return (x * y).sum() / m if m else np.nan


def pr_auc(y, d):
    o = np.argsort(-d, kind='stable'); z, yo = d[o], y[o]; c = np.r_[np.where(z[1:] != z[:-1])[0], len(z) - 1]
    tp = np.cumsum(yo)[c]; return (np.diff(np.r_[0, tp]) * tp / (c + 1)).sum() / yo.sum()


def ma(g): return np.unique(g, return_inverse=True)[1]


def rut(r, *ma_nhom):
    """Mot lan lay lai: trong so luot = tich so lan don vi cua no duoc rut (muc 10, diem 2)."""
    w = 1.
    for c in ma_nhom:
        n = c.max() + 1; w = w * np.bincount(r.integers(0, n, n), minlength=n)[c]
    return w


def khoang(f, *nhom, lan=None, seed=0, tach=False):
    """Khoang 95% cua thong ke f(trong so). f nhan ca hai mo hinh nen luon theo cap.
    tach=True: f(trong so cac tang con lai, so lan rut tang dau). Dung cho AUC trong cong cu, noi so lan rut ho chi duoc tinh mot lan moi cap."""
    r = np.random.default_rng(seed); m = [ma(g) for g in nhom]
    mot = (lambda: (lambda h, w: f(w, h))(rut(r, m[0]), rut(r, *m[1:]))) if tach else (lambda: f(rut(r, *m)))
    b = np.array([mot() for _ in range(lan or CFG['lan'])], float); hop = np.isfinite(b)
    if hop.sum() < 20: return dict(duoi=None, tren=None, lan_hop_le=int(hop.sum()))
    a, z = np.percentile(b[hop], [2.5, 97.5]); return dict(duoi=float(a), tren=float(z), lan_hop_le=int(hop.sum()))


def doc_ket_qua(d, a, z, ng):
    """Bang doc khoa truoc o muc 15; ng = 0,03 hoac 0,02."""
    if d is None or a is None or z is None or not np.isfinite([d, a, z]).all(): return 'KHONG TINH DUOC'
    if a > 0: return 'DAT' if d >= ng else 'Loi nho, duoi nguong'
    if z < 0: return 'Them am thanh lam giam AUC'
    return 'Khong ket luan duoc (khoang chua 0, can tren >= nguong)' if z >= ng else 'Khoang chua 0, can tren < nguong'


def theo_nhom(y, d, f):
    a = np.array([auc(y[f == k], d[f == k]) for k in np.unique(f)]); return float(np.nanmean(a))


def so_cap(y, da, db, f, nhom, ng=None, lan=None, seed=0):
    """da tru db (diem logit), khoang lay lai theo cac nhom doc lap."""
    A, B = AUC(y, da), AUC(y, db); d = A() - B(); k = khoang(lambda w: A(w) - B(w), *nhom, lan=lan, seed=seed)
    o = dict(luot=len(y), AUC_them=float(A()), AUC_moc=float(B()), chenh=float(d), **k,
             chenh_tb_tung_nhom=theo_nhom(y, da, f) - theo_nhom(y, db, f))
    o['hai_cach_trai_dau'] = bool(o['chenh'] * o['chenh_tb_tung_nhom'] < 0)
    if ng is not None: o['nguong'] = ng; o['doc'] = doc_ket_qua(d, k['duoi'], k['tren'], ng)
    return o


class TrongCongCu:
    """W1: AUC trong cung cong cu (>=20 luot moi lop), trong so theo so cap."""
    def __init__(s, y, d, A):
        s.c = [(i, AUC(y[i], d[i])) for i in (np.where(A == a)[0] for a in np.unique(A)) if min(y[i].sum(), (1 - y[i]).sum()) >= 20]

    def __call__(s, w=None, ho=None):                                      # ho: so lan ho cua cong cu duoc rut, nhan MOT lan vao so cap (khong phai binh phuong)
        z = np.array([np.array(a.cap(None if w is None else w[i])) * (1. if ho is None else ho[i[0]]) for i, a in s.c]) if s.c else np.zeros((1, 2)); t = z.sum(0)
        return t[0] / t[1] if t[1] > 0 else np.nan


def cong_cu(A, *cot, it=100):
    """Trung binh theo cong cu, chi cong cu >= it luot."""
    U, n = np.unique(A, return_counts=True); U = U[n >= it]; return U, [np.array([c[A == a].mean() for a in U]) for c in cot]


def chi_so(y, d, f, A, hc=None):
    p = ep(d); c = np.zeros(len(y), bool)
    for k in np.unique(f):
        i = np.where(f == k)[0]; c[i[np.argsort(-d[i], kind='stable')[:max(1, round(.2 * len(i)))]]] = True
    U, (th, du) = cong_cu(A, y, p); n = np.unique(A, return_inverse=True, return_counts=True)
    o = dict(luot=len(y), AUC=auc(y, d), AUC_tb_tung_nhom=theo_nhom(y, d, f), PR_AUC=pr_auc(y, d), ti_le_nen=y.mean(), Brier=((p - y) ** 2).mean(),
             log_loss=-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(), P_20=y[c].mean(), R_20=y[c].sum() / y.sum(),
             AUC_trong_cong_cu=TrongCongCu(y, d, A)(), Spearman_giua_cong_cu=spearman(th, du) if len(U) > 2 else np.nan,
             so_cong_cu_100=len(U), AUC_cong_cu_nang_nhu_nhau=auc(y, d, 1 / n[2][n[1]]))
    if hc is not None:
        g = np.array_split(np.argsort(p, kind='stable'), 10); hc += [dict(o=i, n=len(q), du_doan=p[q].mean(), that=y[q].mean()) for i, q in enumerate(g)]
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in o.items()}


# ------------------------------------------------------------------ may hoc: sklearn cho so that, numpy chi de kiem thu
class MaySK:
    ten = 'sklearn'

    def __init__(s):
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.exceptions import ConvergenceWarning
        s.LR, s.R, s.SS, s.P, s.H, s.CW = LogisticRegression, Ridge, StandardScaler, PCA, HistGradientBoostingClassifier, ConvergenceWarning

    def chuan(s, X, t): return s.SS().fit(X[t]).transform(X)

    def pca(s, X, t, k): return s.P(min(k, len(t), X.shape[1]), random_state=0).fit(X[t]).transform(X)

    def hoc(s, loai, X, y, c, it):
        if loai == 'ridge': m = s.R(alpha=1 / c).fit(X, y); return m.predict, 0
        if loai == 'gb':
            m = s.H(max_iter=200, min_samples_leaf=100, early_stopping=False, random_state=0, **c).fit(X, y); return (lambda Z: m.predict_proba(Z)[:, 1]), 0
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); m = s.LR(C=c, max_iter=it).fit(X, y)
        return (lambda Z: m.predict_proba(Z)[:, 1]), int(any(issubclass(q.category, s.CW) for q in w))


class MayNP:
    """Ban numpy, cung ham mat mat voi sklearn (L2, he so chan khong phat). Khong co boosting."""
    ten = 'numpy (chi kiem thu)'

    def chuan(s, X, t):
        m, d = X[t].mean(0), X[t].std(0); return (X - m) / np.where(d > 1e-12, d, 1)

    def pca(s, X, t, k):
        m = X[t].mean(0); V = np.linalg.eigh(np.cov((X[t] - m).T))[1][:, ::-1][:, :k]; return (X - m) @ V

    def hoc(s, loai, X, y, c, it):
        if loai == 'gb': raise NotImplementedError('boosting can sklearn')
        Z = np.c_[np.ones(len(X)), X]; P = np.eye(Z.shape[1]); P[0, 0] = 0; b = np.zeros(Z.shape[1])
        if loai == 'ridge': b = np.linalg.solve(Z.T @ Z + P / c, Z.T @ y); return (lambda Q: np.c_[np.ones(len(Q)), Q] @ b), 0
        for _ in range(50):
            p = ep(Z @ b); d = np.linalg.solve(c * (Z.T * (p * (1 - p) + 1e-9)) @ Z + P, c * Z.T @ (p - y) + P @ b); b = b - d
            if np.abs(d).max() < 1e-8: return (lambda Q: ep(np.c_[np.ones(len(Q)), Q] @ b)), 0
        return (lambda Q: ep(np.c_[np.ones(len(Q)), Q] @ b)), 1


# ------------------------------------------------------------------ du lieu va lich su nguoi nghe
def doc_luot(f_data, f_ho):
    """Moi luot cua data.csv, xep theo (uid, luot) nhu vo2.py; tra ve dict mang + bang cong don theo ho."""
    ho = {r['attack_id']: r['ho'] for r in csv.DictReader(open(f_ho, encoding='utf-8'))}
    R = list(csv.DictReader(open(f_data, encoding='utf-8', newline=''))); R.sort(key=lambda r: (r['uid'], int(r['rounds_played'])))
    ngoai = lambda r: r['attack_id'].startswith(('ASVSpoof5', 'dev01'))
    thieu = {r['attack_id'] for r in R if r['true_label'] == 'fake' and not ngoai(r) and r['attack_id'] != 'InTheWild'} - set(ho)
    if thieu: sys.exit('DUNG: cong cu khong co trong vo_ho.csv: %s' % sorted(thieu))
    if len({ch(a) for a in ho}) != len(ho): sys.exit('DUNG: ten cong cu dung nhau sau khi bo dau')
    q = lambda k: np.array([r[k] for r in R])
    d = dict(G=q('uid'), A=q('attack_id'), F=q('filename'), luot=q('rounds_played').astype(int), gia=q('true_label') == 'fake',
             y=(q('user_decision') == 'real').astype(int), may=(q('ml_decision') == 'real').astype(int))
    d['H'] = np.array([ho.get(a, '') if g else '' for a, g in zip(d['A'], d['gia'])])
    d['ngoai'] = np.array([ngoai(r) for r in R]); d['trong_bang'] = d['H'] != ''
    thay = set(); d['lan_dau'] = np.array([(k not in thay, thay.add(k))[0] for k in zip(d['G'], d['A'], d['F'])])
    c = co.Counter(zip(d['G'], d['luot'])); trung = {g for (g, _), v in c.items() if v > 1}; d['luot_trung'] = np.array([g in trung for g in d['G']])
    d['ho_ten'] = sorted(set(ho.values())); d.update(lich_su(d)); return d


def lich_su(d):
    """LS[i, ho, :] = truoc luot i, nguoi nay da co bao nhieu: luot, noi 'that', dung, luot gia, bi lua. Cot ho cuoi = ngoai bang ho."""
    ten = {h: i for i, h in enumerate(d['ho_ten'])}; m = len(ten)
    cua = dict(zip(d['A'], d['H'])); hh = np.array([ten[h] if h else ten.get(cua.get(HO_NGOAI.get(a, ''), ''), m) for h, a in zip(d['H'], d['A'])])
    N = len(d['y']); LS = np.zeros((N, m + 1, 5), np.int16); n = np.zeros(N, int); ac, nguoi, dem = None, None, 0
    for i in range(N):
        if d['G'][i] != nguoi: nguoi, ac, dem = d['G'][i], np.zeros((m + 1, 5), np.int16), 0
        LS[i] = ac; n[i] = dem; that, g = d['y'][i], d['gia'][i]
        ac[hh[i]] += np.array([1, that, that != g, g, that and g], np.int16); dem += 1
    return dict(LS=LS, n=n)


def quen(d, giu, t=None):
    """Khoi thoi quen. giu = cac ho dang giu lai (bi xoa khoi lich su); t = chi so tap hoc neu can keo ve trung binh tap hoc (N2)."""
    bo = np.array([h in giu for h in d['ho_ten']] + [False]); c = d['LS'][:, ~bo].sum(1).astype(float); k = CFG['keo']
    ti = lambda a, b, p: lo((c[:, a] + k * p) / (c[:, b] + k)); n = d['n']
    if t is None: q = ti(1, 0, CFG['nen']); them = []
    else:
        tb = lambda a, b: np.clip(c[t, a].sum() / max(c[t, b].sum(), 1), .01, .99)
        q = ti(1, 0, tb(1, 0)); them = [ti(2, 0, tb(2, 0)), ti(4, 3, tb(4, 3))]
    return np.stack([q, q * np.minimum(n, 20) / 20, np.log1p(n)] + them, 1)


def doc_dac_trung(tep):
    """Gop dac trung theo doan. tep: dict duong dan (tieng, loi, diem, moi). Tra ve T (mang theo doan) va chi muc."""
    E = np.load(tep['tieng'], allow_pickle=False); k = [str(x) for x in E['k']]; T = dict(e=E['e'].astype(np.float32), L=E['L'].astype(float), sr=E['s'].astype(float), v2=np.ones(len(k), bool))
    if tep.get('moi'):
        Q = np.load(tep['moi'], allow_pickle=False); km = [str(x) for x in Q['k']]
        if set(k) & set(km): sys.exit('DUNG: doan moi trung doan V2')
        k += km; T = dict(e=np.r_[T['e'], Q['e'].astype(np.float32)], L=np.r_[T['L'], Q['L']], sr=np.r_[T['sr'], Q['s']], v2=np.r_[T['v2'], np.zeros(len(km), bool)])
    ix = {x: i for i, x in enumerate(k)}; n = len(k)
    Lo = np.load(tep['loi'], allow_pickle=False); j = {str(x): i for i, x in enumerate(Lo['k'])}
    thieu = [x for x in k if x not in j]
    if thieu: sys.exit('DUNG: loi.npz thieu %d doan, chay lai trich_diem.py --viec loi' % len(thieu))
    p = [j[x] for x in k]; T['le'] = Lo['e'][p].astype(np.float32); T['chu'] = Lo['chu'][p].astype(float); T['co_loi'] = Lo['co_loi'][p]; T['L_meta'] = Lo['L_meta'][p]
    T['mos'], T['do'], T['tc'] = np.full(n, np.nan), np.full(n, np.nan), np.full((n, 12), np.nan)
    if tep.get('diem'):
        so = lambda x: float(x) if x not in ('', None) else np.nan
        for r in csv.DictReader(open(tep['diem'], encoding='utf-8')):
            if r['k'] in ix: i = ix[r['k']]; T['mos'][i], T['do'][i] = so(r['mos']), so(r['do']); T['tc'][i] = [so(r['tc%d' % q]) for q in range(12)]
    return T, ix, k


def ghep(R, ix):
    """seg[i] = chi so doan cua luot i, -1 neu khong co dac trung."""
    muc = {ch(k.split('/')[-2]): k.rsplit('/', 1)[0] for k in ix}
    return np.array([ix.get(muc.get(ch(a), '') + '/' + f, -1) if g and not o else -1 for a, f, g, o in zip(R['A'], R['F'], R['gia'], R['ngoai'])])


LUOT = ['G', 'A', 'F', 'luot', 'y', 'may', 'H', 'LS', 'n', 'luot_trung', 'seg', 'v2']


def loc(d, m): return {k: (v[m] if k in LUOT else v) for k, v in d.items()}


def bang(R, T, m): d = {k: R[k] for k in LUOT if k in R}; d['ho_ten'] = R['ho_ten']; d['T'] = T; d['v2'] = np.array([s >= 0 and bool(T['v2'][s]) for s in R['seg']]); return loc(d, m)


# ------------------------------------------------------------------ khoi dau vao, chi khop tren tap hoc
def khoi(may, d, ten, t, giu):
    T, s = d['T'], d['seg']
    def pc(X, k):
        P = may.pca(may.chuan(X, t), t, k); return P / P[t].std()      # nhu ham z cua vo2.py
    if ten == 'quen_M': X = quen(d, giu)
    elif ten == 'quen_N': X = quen(d, giu, t)
    elif ten == 'dai': X = np.c_[np.log(T['L'][s] + .1), T['L'][s]]
    elif ten == 'chu': X = np.c_[np.log1p(T['chu'][s, 0]), T['chu'][s, 0] / np.maximum(T['L'][s], .3), T['chu'][s, 1]]
    elif ten == 'loi': return pc(T['le'][s], CFG['loi'])
    elif ten[:2] == 'am': return pc(T['e'][s], int(ten[2:] or CFG['am']))
    elif ten == 'loi_manh':
        b = np.array([sach(f) for f in d['F']]); X = np.c_[T['le'][s], (b[:, None] == np.unique(b[t])), T['chu'][s, 2:]]
    elif ten == 'sr': X = np.log(T['sr'][s])[:, None]
    elif ten in ('mos', 'do'): X = T[ten][s][:, None]
    elif ten == 'tc':
        X = T['tc'][s].copy(); m = np.nan_to_num(np.nanmedian(X[t], 0)); X = np.where(np.isnan(X), m, X)
    elif ten == 'biet':                                                    # [G12] moc tham khao, dung thong tin bi cam
        a = ma(d['A']); S, n, p = np.bincount(a, d['y']), np.bincount(a), (d['y'].sum() - d['y']) / (len(d['y']) - 1); X = lo((S[a] - d['y'] + 10 * p) / (n[a] - 1 + 10))[:, None]
    else: raise KeyError(ten)
    if not np.isfinite(X).all(): raise ValueError('khoi %s con gia tri thieu' % ten)
    return may.chuan(X, t)


def chia(u, n, s): return {a: i % n for i, a in enumerate(np.random.default_rng(s).permutation(u))}   # y nguyen vo2.py


def kiem_ro(d, t, v, theo_ho, bo_cau, giu, nghiem):
    """Dung ngay neu tap hoc va tap thu dinh nhau. Chay o moi nhom ngoai lan nhom trong."""
    k = 'H' if theo_ho else 'A'
    assert len(t) and len(v) and not set(t) & set(v), 'trung dong'
    assert not set(d[k][t]) & set(d[k][v]), 'trung ' + k
    if bo_cau: assert not set(d['F'][t]) & set(d['F'][v]), 'trung cau'
    if nghiem: assert set(d['H'][v]) <= giu, 'lich su con chua ho dang giu lai'


def chay(may, d, ten, theo_ho=True, nghiem=True, bo_cau=True, seed=0, it=2000, ban_do=None, nguoi_moi=False, so_ho=None, nhom_chay=None, noi=print):
    """Kiem dinh cheo long. Moi mo hinh trong `ten` dung chung cach chia, cung tap hoc.
    ban_do: dict don vi -> nhom, de cac phep phu giu nguyen cach chia cua phep 2. so_ho=(m, seed): D7."""
    g = d['H'] if theo_ho else d['A']; y = d['y']; f = ban_do or chia(np.unique(g), CFG['nhom'], seed); F = np.array([f[a] for a in g])
    if nguoi_moi: q = chia(np.unique(d['G']), 5, seed); Q = np.array([q[a] for a in d['G']])
    O = {n: np.full(len(y), np.nan) for n in ten}; cb = []; t0 = time.time()
    luoi = {n: GB if MH[n][0] == 'gb' else CS for n in ten}

    def tap(t, v):                                                         # bo cau trung khoi tap hoc
        return t[~np.isin(d['F'][t], d['F'][v])] if bo_cau else t

    def khop(t, v, giu, cau):
        K = {}
        for n in ten:
            for b in MH[n][1]:
                if b not in K: K[b] = np.asarray(khoi(may, d, b, t, giu))
            X = np.concatenate([K[b] for b in MH[n][1]], 1)
            for c in cau[n]: p, w = may.hoc(MH[n][0], X[t], y[t], c, it); yield n, c, p(X[v]), p(X[t]), w

    for k in (sorted(set(F)) if nhom_chay is None else nhom_chay):
        for j in (range(5) if nguoi_moi else [None]):
            v = np.where((F == k) & (True if j is None else Q == j))[0]; t = np.where((F != k) & (True if j is None else Q != j))[0]
            if so_ho: h = np.random.default_rng(1000 * so_ho[1] + int(k)).permutation(np.unique(g[t]))[:so_ho[0]]; t = t[np.isin(g[t], h)]
            if not len(v): continue
            t = tap(t, v); giu = {h for h, a in zip(d['H'], F) if a == k} if nghiem else set(); kiem_ro(d, t, v, theo_ho, bo_cau, giu, nghiem)
            trong = chia(np.unique(g[t]), CFG['trong'], 1); I = np.full(len(y), -1); I[t] = [trong[a] for a in g[t]]; sc = {n: np.zeros(len(luoi[n])) for n in ten}; cw = co.Counter()
            for i in range(CFG['trong']):
                v1 = np.where(I == i)[0]; t1 = tap(np.where((I >= 0) & (I != i))[0], v1); g1 = giu | set(d['H'][v1]) if nghiem else set(); kiem_ro(d, t1, v1, theo_ho, bo_cau, g1, nghiem)
                for n, c, p, _, w in khop(t1, v1, g1, luoi): sc[n][luoi[n].index(c)] += spearman(y[v1], p) if MH[n][0] == 'ridge' else auc(y[v1], p); cw[n] += w
            chon = {n: int(np.nan_to_num(sc[n], nan=-9).argmax()) for n in ten}
            for n, c, p, pt, w in khop(t, v, giu, {n: [luoi[n][chon[n]]] for n in ten}):
                rg = MH[n][0] == 'ridge'; O[n][v] = p if rg else lo(np.clip(p, 1e-4, 1 - 1e-4))
                cb.append(dict(mo_hinh=n, nhom=int(k), nhom_nguoi=j, cau_hinh=c, o_mep=None if MH[n][0] == 'gb' else chon[n] in (0, len(CS) - 1), diem_trong=float(sc[n][chon[n]] / CFG['trong']),
                               canh_bao_trong=cw[n], canh_bao_ngoai=w, luot_hoc=len(t), luot_thu=len(v), ho_hoc=len(set(d['H'][t])), diem_hoc=float((spearman if rg else auc)(y[t], pt)),
                               ti_le_hoc=float(y[t].mean())))
        noi('  nhom %s xong, %.0f giay' % (k, time.time() - t0), flush=True)
    return dict(O=O, F=F * 5 + Q if nguoi_moi else F, cau_hinh=cb, giay=time.time() - t0)


# ------------------------------------------------------------------ mot lan chay
KV2 = dict(theo_ho=False, nghiem=False, bo_cau=False, it=300)             # cach chay cua V2, dung chung de khoa bo nho dem khop


def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [js(v) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (float, np.floating)): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    return o


def khoa_chay(d, kw):
    h = hashlib.sha256()
    for k in ('G', 'A', 'F', 'H', 'luot', 'y', 'seg'): h.update('|'.join(map(str, d[k].tolist())).encode())
    h.update(np.ascontiguousarray(d['LS']).tobytes()); h.update(repr(sorted((k, sorted((str(a), int(b)) for a, b in v.items()) if isinstance(v, dict) else v) for k, v in kw.items())).encode()); return h.hexdigest()


class Lan:
    def __init__(s, a, may, R, T, ix, seg):
        s.a, s.may, s.R, s.T, s.ix = a, may, R, T, ix; R['seg'] = seg; s.ra = a.ra; os.makedirs(s.ra, exist_ok=True)
        co_tep = seg >= 0; v2 = co_tep & np.array([i >= 0 and T['v2'][i] for i in seg])
        s.sach = R['trong_bang'] & R['lan_dau']                            # 19.305 luot, chua can tieng
        s.dv2 = bang(R, T, v2); s.d2 = bang(R, T, v2 & s.sach); s.dm = bang(R, T, co_tep & ~v2 & s.sach)
        s.co_diem = np.isfinite(T['mos']) & np.isfinite(T['do'])

    def ghi(s, ten, o):
        o = js(o); json.dump(o, open(os.path.join(s.ra, ten + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, allow_nan=False); print('>>', ten, json.dumps(o, ensure_ascii=False)[:1500], flush=True); return o

    def csv(s, ten, H):
        if H:
            cot = list(dict.fromkeys(k for h in H for k in h))
            with open(os.path.join(s.ra, ten + '.csv'), 'w', newline='', encoding='utf-8') as f: w = csv.DictWriter(f, cot); w.writeheader(); w.writerows(H)

    def cv(s, ten, d, mo_hinh, **kw):
        """Chay hoac doc lai (dut phien thi chay tiep). Du doan theo luot luu o dd_<ten>.npz."""
        p = os.path.join(s.ra, 'dd_%s.npz' % ten); kh = khoa_chay(d, kw)
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            if str(z['khoa']) == kh and len(z['y']) == len(d['y']) and (z['y'] == d['y']).all() and all('m_' + n in z.files for n in mo_hinh): return {n: z['m_' + n] for n in mo_hinh}, z['nhom']
            sys.exit('DUNG: %s khong khop du lieu hien tai; dung thu muc --ra moi' % p)
        print('-- chay', ten, mo_hinh, 'luot', len(d['y']), flush=True); r = chay(s.may, d, mo_hinh, **kw)
        np.savez_compressed(p + '.tmp.npz', y=d['y'], uid=d['G'], attack_id=d['A'], filename=d['F'], luot=d['luot'], nhom=r['F'], seed=kw.get('seed', 0), khoa=kh, **{'m_' + n: v for n, v in r['O'].items()})
        s.csv('cau_hinh_' + ten, r['cau_hinh']); json.dump(dict(giay=r['giay'], canh_bao=sum(c['canh_bao_trong'] + c['canh_bao_ngoai'] for c in r['cau_hinh'])), open(os.path.join(s.ra, 'tg_%s.json' % ten), 'w')); os.replace(p + '.tmp.npz', p)
        return r['O'], r['F']

    ban_do = property(lambda s: chia(np.unique(s.d2['H']), CFG['nhom'], 0))
    hai = staticmethod(lambda d: (d['H'], d['G']))                         # lay lai hai chieu: ho x nguoi

    def phu(s, ten, d, moc, them, ng=None, **kw):
        kw.setdefault('ban_do', s.ban_do); O, F = s.cv(ten, d, [moc, them], **kw); return so_cap(d['y'], O[them], O[moc], F, s.hai(d), ng)

    # ---- muc 5: kiem hop le truoc khi xem AUC; bang 1
    def kiem(s):
        T, d = s.T, s.dv2; v = T['v2']; lech = np.abs(T['L'] - T['L_meta'])[v & np.isfinite(T['L_meta'])]
        o = dict(luot=len(d['y']), cong_cu=len(set(d['A'])), nguoi=len(set(d['G'])), doan_co_tieng=int(v.sum()), ti_le_tieng=float(v.sum() / CFG['doan_v2']), ti_le_co_loi=float(T['co_loi'][v].mean()),
                 loi_rong=int((T['chu'][v, 0] == 0).sum()), cong_cu_khong_co_loi=sorted({k.split('/')[-2] for k, i in s.ix.items() if v[i]} - {k.split('/')[-2] for k, i in s.ix.items() if v[i] and T['co_loi'][i]}),
                 lech_do_dai_qua_0_05=float((lech > .05).mean()) if len(lech) else None)
        if s.a.tep.get('kiem_lo'):                                         # muc 17, loi 16: nhung lo 1 so voi nhung V2 (co dem so 0)
            z = np.load(s.a.tep['kiem_lo']); q = [(e, T['e'][s.ix[str(k)]]) for k, e in zip(z['k'], z['e']) if str(k) in s.ix]; c = [np.corrcoef(a, b)[0, 1] for a, b in q]
            o['lo_1_so_V2'] = dict(doan=len(c), tuong_quan_trung_vi=np.median(c), tuong_quan_nho_nhat=min(c), lech_tuong_doi_trung_vi=np.median([np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in q])) if c else None
        o['dat'] = dict(V0=o['luot'] >= 5000 and o['cong_cu'] >= 40 and o['nguoi'] >= 500, loi=o['ti_le_co_loi'] >= .95, tieng=o['ti_le_tieng'] >= .95, khong_mat_meta=not o['cong_cu_khong_co_loi'],
                        log='nguoi chay da xac nhan qua --da_kiem_log' if s.a.da_kiem_log else 'CHUA: dong hong, XONG VO2 phai xem trong /log')
        o['hop_le'] = all(x is True for k, x in o['dat'].items() if k != 'log'); s.ghi('01_hop_le', o)
        R = s.R; g = R['gia'] & ~R['ngoai']; co_mlaad = np.isin(R['A'], [a for a in set(R['A']) if ch(a) in {ch(k.split('/')[-2]) for k in s.ix}]); B = []
        for t, m in (('Giong gia, bo ASVspoof5 va dev01', g), ('Bo InTheWild', g & R['trong_bang']), ('Lan nghe dau', s.sach), ('Co thu muc trong tep dac trung', s.sach & co_mlaad), ('Co tieng trong phan V2 (phep 2)', s.sach & (R['seg'] >= 0) & np.array([i >= 0 and T['v2'][i] for i in R['seg']]))):
            B.append(dict(buoc=t, luot=int(m.sum()), doan=len(set(zip(R['A'][m], R['F'][m]))), cong_cu=len(set(R['A'][m])), ho=len(set(R['H'][m]) - {''}), nguoi=len(set(R['G'][m])), bi_lua=float(R['y'][m].mean())))
        s.csv('bang_1_du_lieu', B); s.ghi('01_dong_chay', B); return o

    # ---- V2: tai tao, khoang mot chieu nhu vo2.py, them khoang hai chieu, M4-M1, V3
    def v2(s):
        d = s.dv2; O, F = s.cv('v2', d, ['M1', 'M2', 'M3', 'M4'], **KV2); y = d['y']; o = {}
        z = np.load(s.a.tep['du_doan']); ten = dict(M1='thoi_quen', M2='moc_quen_do_dai_loi', M3='chi_am_thanh', M4='am_thanh_moc'); khop = len(z['y']) == len(y) and (z['y'] == y).all() and (z['A'] == d['A']).all() and (z['G'] == d['G']).all()
        o['tai_tao'] = {n: dict(goc=float(auc(z['y'], z[c])), lai=float(auc(y, O[n]))) for n, c in ten.items()}; o['cung_dong'] = bool(khop)
        o['lech_lon_nhat'] = float(np.max([abs(x['goc'] - x['lai']) for x in o['tai_tao'].values()])); o['dat_tai_tao'] = bool(khop and o['lech_lon_nhat'] < .001)
        if not o['dat_tai_tao']: s.ghi('02_v2_tai_tao_HONG', o); sys.exit('DUNG (muc 19): chua tai tao duoc V2 trong 0,001. Tim nguyen nhan, khong chay tiep.')
        g4, g2, may = z[ten['M4']], z[ten['M2']], z['may_do_san_co']; r = np.random.default_rng(0); q = {}   # dung thu tu rut cua vo2.py
        for t, gr in (('cong_cu', d['A']), ('nguoi', d['G'])):
            c = ma(gr); P4 = AUC(y, g4)
            for n, x in (('M4-M2', g2), ('M4-may_do_cung', may)): Px = AUC(y, x); b = [P4(w) - Px(w) for w in (rut(r, c) for _ in range(CFG['lan_v2']))]; q[n, t] = [float(v) for v in np.percentile(b, [2.5, 97.5])]
        for n, x, ng in (('M4-M2', g2, .03), ('M4-may_do_cung', may, .02)):
            rong = max((q[n, t] for t in ('cong_cu', 'nguoi')), key=lambda k: k[1] - k[0]); dl = float(auc(y, g4) - auc(y, x)); h = so_cap(y, g4, x, F, (d['A'], d['G']))
            o[n] = dict(chenh=dl, theo_cong_cu=q[n, 'cong_cu'], theo_nguoi=q[n, 'nguoi'], khoang_quyet_dinh=rong, nguong=ng, doc=doc_ket_qua(dl, *rong, ng), hai_chieu=[h['duoi'], h['tren']], chenh_tb_tung_nhom=h['chenh_tb_tung_nhom'], hai_cach_trai_dau=h['hai_cach_trai_dau'], AUC_them=h['AUC_them'], AUC_moc=h['AUC_moc'])
        o['M4-M1'] = so_cap(y, g4, z[ten['M1']], F, (d['A'], d['G'])); o['M2_kem_M1'] = bool(auc(y, g2) < auc(y, z[ten['M1']])); s.ghi('02_v2', o); s.csv('chi_so_v2', [dict(mo_hinh=n, **chi_so(y, z[c], F, d['A'])) for n, c in ten.items()]); return o

    # ---- phep 2 va H0
    def phep2(s):
        d = s.d2; dem = ['M1', 'M2', 'M3', 'M4', 'N2', 'N4']; O, F = s.cv('ho', d, dem); o = dict(phep_2=so_cap(d['y'], O['N4'], O['N2'], F, s.hai(d), .03), D1=so_cap(d['y'], O['M4'], O['M2'], F, s.hai(d)))
        o['H0'] = s.phu('ho_truc_tuyen', d, 'N2', 'N4', .03, nghiem=False); return s.ghi('03_phep_2', o)

    # ---- muc 11
    def rq1b(s):
        d = s.d2; y, A = d['y'], d['A']; O, F = s.cv('ho', d, ['N2', 'N4']); h = s.hai(d); o = {}; am = O['N4'] - O['N2']
        o['S1_co_bo_cau'] = so_cap(y, O['N4'], O['N2'], F, h); o['S1_khong_bo_cau'] = s.phu('khong_bo_cau', d, 'N2', 'N4', bo_cau=False); o['S2'] = s.phu('loi_manh', d, 'N2T', 'N2T+am')
        o['S3'] = cung_cau(y, am, d['F'], A); a, b = TrongCongCu(y, O['N4'], A), TrongCongCu(y, O['N2'], A)
        o['W1'] = dict(N4=a(), N2=b(), chi_phan_am=TrongCongCu(y, am, A)(), so_cong_cu=len(a.c), chenh=a() - b(), **khoang(lambda w, m: a(w, m) - b(w, m), *h, tach=True)); o['W1']['duoc_viet_which_clips'] = bool((o['W1']['duoi'] or 0) > 0)
        U, (th, p4, p2) = cong_cu(A, y, ep(O['N4']), ep(O['N2'])); ho_u = np.array([d['H'][A == u][0] for u in U]); r = np.random.default_rng(0); o['W2'] = dict(so_cong_cu=len(U), N4=spearman(th, p4), N2=spearman(th, p2), theo_cong_cu=lai_hang(th, p4, U), theo_ho=lai_hang(th, p4, ho_u))
        c = ma(A); tb = (np.bincount(c, am) / np.bincount(c))[c]; giua = so_cap(y, O['N2'] + tb, O['N2'], F, h); toan = AUC(y, O['N4']); g_ = lambda w=None: auc(y, O['N2'] + (np.bincount(c, am if w is None else am * w) / np.maximum(np.bincount(c, w), 1e-12))[c], w); o['W3'] = dict(giua=giua, trong_cong_cu=toan() - g_(), **khoang(lambda w: toan(w) - g_(w), *h))
        X = np.c_[np.ones(s.sach.sum()), np.log1p(s.R['n'][s.sach])]; q = lambda k: s.R[k][s.sach]; N = dict(nguoi=q('G'), ho=q('H'), cong_cu=q('A'), cau=q('F'), doan=np.char.add(np.char.add(q('A'), '/'), q('F'))); 
        try: o['phuong_sai_tuyen_tinh'] = phuong_sai(q('y'), X, N)
        except np.linalg.LinAlgError as e: o['phuong_sai_tuyen_tinh'] = dict(loi='ma tran suy bien: %r' % e)
        s.ghi('04_rq1b', o); s.ghi('04_phuong_sai_hon_hop', hon_hop(q('y'), X, N)); return o

    # ---- phep 3, V3 mem
    def phep3(s):
        v = s.T['v2']; ti = float(s.co_diem[v].mean())
        if ti < .95: return s.ghi('05_phep_3', dict(chua_lam=True, ly_do='Chua co tep diem MOS va may do, hoac moi cham %.1f%% doan (can 95%%). Khong duoc noi "ngoai MOS va may do".' % (100 * ti)))
        d = loc(s.d2, s.co_diem[s.d2['seg']]); kw = dict(ban_do=s.ban_do); O, F = s.cv('phep3', d, ['N2', 'N4', 'N5', 'N6', 'A5_mos', 'A5_do'], **kw); y, h = d['y'], s.hai(d)
        o = dict(chua_lam=False, ti_le_doan_co_diem=ti, luot_bo_vi_thieu_diem=len(s.d2['y']) - len(y), phep_3=so_cap(y, O['N6'], O['N5'], F, h, .02), N5_tru_N2=so_cap(y, O['N5'], O['N2'], F, h), A5_mos=so_cap(y, O['A5_mos'], O['N2'], F, h), A5_do=so_cap(y, O['A5_do'], O['N2'], F, h), phep_2_tren_cung_luot=so_cap(y, O['N4'], O['N2'], F, h))
        o['H0_phep_3'] = s.phu('phep3_truc_tuyen', d, 'N5', 'N6', .02, nghiem=False); z = np.load(s.a.tep['du_doan']); m = s.co_diem[s.dv2['seg']]; dv = loc(s.dv2, m); _, Fv = s.cv('v2', s.dv2, ['M4'], **KV2)
        o['V3_mem'] = so_cap(dv['y'], z['am_thanh_moc'][m], s.T['do'][dv['seg']], Fv[m], (dv['A'], dv['G']), .02); o['chieu_may_do'] = 'da kiem bang giong that' if getattr(s.a, 'chieu_da_kiem', False) else 'CHUA KIEM bang giong that: khong viet ket luan co huong'; s.csv('chi_so_phep3', [dict(mo_hinh=n, **chi_so(y, O[n], F, d['A'])) for n in O]); return s.ghi('05_phep_3', o)

    # ---- RQ2
    def rq2(s):
        R, m = s.R, s.sach; A, H, y, may = (R[k][m] for k in ('A', 'H', 'y', 'may')); o = {}; F = R['F'][m]; U, (ng, mm) = cong_cu(A, y, may); hu = np.array([H[A == u][0] for u in U])
        def mot(x, z, h): return dict(so_cong_cu=len(x), spearman=spearman(x, z), kendall_b=kendall_b(x, z), theo_cong_cu=lai_hang(x, z, np.arange(len(x))), theo_ho=lai_hang(x, z, h))
        def doan(A, F, *c): k = ma(np.char.add(np.char.add(A, '/'), F)); n = np.bincount(k); i = np.unique(k, return_index=True)[1]; return A[i], [np.bincount(k, v) / n for v in c]
        o['a_ml_decision'] = dict(co_truoc_ke_hoach=True, cong_cu_may_0=int((mm == 0).sum()), **mot(ng, mm, hu)); Ad, (yd, md) = doan(A, F, y, may); tb = lambda Ad, c: np.array([c[Ad == u].mean() for u in U]); o['a_moi_doan_nang_nhu_nhau'] = mot(tb(Ad, yd), tb(Ad, md), hu)
        sg = R['seg'][m]; c = (sg >= 0) & np.isfinite(s.T['do'][sg])
        if np.isfinite(s.T['do'][s.T['v2']]).mean() < .95: o['b_diem_mem'] = 'CHUA LAM: thieu tep diem may do'
        else:
            A2, y2, d2, F2 = A[c], y[c], s.T['do'][sg[c]], F[c]; U = np.array([u for u in U if (A2 == u).sum()]); hu = np.array([H[A == u][0] for u in U]); o['b_diem_mem'] = mot(tb(A2, y2), tb(A2, d2), hu); Ad, (yd, dd) = doan(A2, F2, y2, d2); o['b_moi_doan_nang_nhu_nhau'] = mot(tb(Ad, yd), tb(Ad, dd), hu)
            w = TrongCongCu(y2, d2, A2); o['b_trong_cong_cu'] = dict(AUC=w(), so_cong_cu=len(w.c), **khoang(w, H[c], R['G'][m][c], tach=True)); s.csv('hinh_4', [dict(cong_cu=u, ho=h, luot=int((A2 == u).sum()), nguoi_bi_lua=y2[A2 == u].mean(), diem_may=d2[A2 == u].mean()) for u, h in zip(U, hu)])
        o['chieu_may_do_mem'] = 'da kiem bang giong that' if getattr(s.a, 'chieu_da_kiem', False) else 'CHUA KIEM bang giong that: khong viet ket luan co huong'
        return s.ghi('06_rq2', o)

    # ---- muc 14: doan chua dung, khong chon lai gi
    def moi(s):
        if not len(s.dm['y']): return s.ghi('07_doan_moi', dict(chua_lam=True, ly_do='chua co nhung_moi.npz'))
        o = {}; dung = dict(M=(s.dv2, 'v2', 'A', False, 'M2', 'M4', 300, chia(np.unique(s.dv2['A']), CFG['nhom'], 0)), N=(s.d2, 'ho', 'H', True, 'N2', 'N4', 2000, s.ban_do))
        for ky, (cu, tep, g, nghiem, a, b, it, f) in dung.items():
            s.cv(tep, cu, [a, b], **(KV2 if tep == 'v2' else {})); C = {(r['mo_hinh'], int(r['nhom'])): float(r['cau_hinh']) for r in csv.DictReader(open(os.path.join(s.ra, 'cau_hinh_%s.csv' % tep), encoding='utf-8'))}
            m = np.isin(s.dm[g], list(f)); q = loc(s.dm, m); d = {k: (np.concatenate([cu[k], q[k]]) if k in LUOT else v) for k, v in cu.items()}; n0 = len(cu['y']); F = np.array([f[x] for x in d[g]]); O = {a: np.full(len(F), np.nan), b: np.full(len(F), np.nan)}; moi_ = np.arange(len(F)) >= n0
            for k in sorted(set(F[n0:])):
                v = np.where(moi_ & (F == k))[0]; t = np.where(~moi_ & (F != k))[0]
                if nghiem: t = t[~np.isin(d['F'][t], d['F'][F == k])]
                giu = {h for h, z in f.items() if z == k} if nghiem else set(); kiem_ro(d, t, v, nghiem, nghiem, giu, nghiem)
                for n in (a, b): X = np.concatenate([khoi(s.may, d, z, t, giu) for z in MH[n][1]], 1); p, _ = s.may.hoc('lr', X[t], d['y'][t], C[n, k], it); O[n][v] = lo(np.clip(p(X[v]), 1e-4, 1 - 1e-4))
            O = {n: v[n0:] for n, v in O.items()}; r = so_cap(q['y'], O[b], O[a], F[n0:], (q[g], q['G'])); r.update(doan=len(set(q['seg'])), luot_bo_vi_nhom_la=int((~m).sum()), doc='lap lai duoc tren doan moi' if r['chenh'] > 0 and (r['duoi'] or 0) > 0 else 'chua lap lai duoc'); o['%s-%s' % (b, a)] = r
            np.savez_compressed(os.path.join(s.ra, 'dd_doan_moi_%s.npz' % ky), y=q['y'], uid=q['G'], attack_id=q['A'], filename=q['F'], nhom=F[n0:], **{'m_' + n: v for n, v in O.items()})
        return s.ghi('07_doan_moi', o)

    # ---- muc 10, diem 4: dao dong do cach chia
    def seed(s):
        o = co.defaultdict(list); H = []
        for r in range(1, 6):
            O, F = s.cv('v2_seed%d' % r, s.dv2, ['M1', 'M2', 'M4'], theo_ho=False, nghiem=False, bo_cau=False, it=300, seed=r); y = s.dv2['y']; o['M4-M2'].append(auc(y, O['M4']) - auc(y, O['M2'])); o['M4-M1'].append(auc(y, O['M4']) - auc(y, O['M1']))
            O, F = s.cv('ho_seed%d' % r, s.d2, ['N2', 'N4'], seed=r); y = s.d2['y']; o['N4-N2'].append(auc(y, O['N4']) - auc(y, O['N2']))
            if s.co_diem[s.T['v2']].mean() >= .95: d = loc(s.d2, s.co_diem[s.d2['seg']]); O, F = s.cv('phep3_seed%d' % r, d, ['N5', 'N6'], seed=r, ban_do=chia(np.unique(s.d2['H']), CFG['nhom'], r)); o['N6-N5'].append(auc(d['y'], O['N6']) - auc(d['y'], O['N5']))
        return s.ghi('08_nam_seed', {k: dict(trung_binh=np.mean(v), nho_nhat=min(v), lon_nhat=max(v), tung_seed=v) for k, v in o.items()})

    # ---- muc 12; xep theo thu tu KHONG BO truoc, phan duoc bo sau
    def phu_luc(s):
        d = s.d2; o = {}; hoi = s.hai(d); y = d['y']; R_ = lambda k: s.ghi('09_phu_' + k, o[k])
        n2, _ = s.cv('ho', d, ['N2', 'N4'])
        def hai(ten, moc, them): O, F = s.cv(ten, d, [moc, them], ban_do=s.ban_do); return O, F
        for k, m in (('D2_bo_griffin_lim', d['H'] != 'griffin_lim'), ('D2_bo_ljspeech', d['H'] != 'ljspeech'), ('D3_bo_nguoi_trung_luot', ~d['luot_trung'])): o[k] = s.phu(k, loc(d, m), 'N2', 'N4'); R_(k)
        for k in ('A2', 'A4', 'A1'):
            O, F = hai(k, k + '_moc', k + '_am'); o[k] = so_cap(y, O[k + '_am'], O[k + '_moc'], F, hoi)
            if k == 'A2': o[k] = dict(o[k], loi_dong_gop_vao_moc=so_cap(y, n2['N2'], O['A2_moc'], F, hoi), loi_dong_gop_khi_co_am=so_cap(y, n2['N4'], O['A2_am'], F, hoi))
            R_(k)
        if s.may.ten == 'sklearn': o['G4-G2'] = s.phu('boosting', d, 'G2', 'G4'); R_('G4-G2')
        O, F = s.cv('biet', d, ['biet_cong_cu'], ban_do=s.ban_do); o['biet_cong_cu'] = so_cap(y, O['biet_cong_cu'], n2['N2'], F, hoi); R_('biet_cong_cu')
        O0, F0 = s.cv('ho', d, ['N2', 'N4'])
        for k, m in (('D4_bo_luot_1', d['luot'] > 1), ('D4_ba_luot_dau', d['luot'] <= 3), ('D4_tu_luot_11', d['luot'] >= 11)): o[k] = dict(s.phu(k, loc(d, m), 'N2', 'N4'), chi_cat_tap_thu=so_cap(y[m], O0['N4'][m], O0['N2'][m], F0[m], s.hai(loc(d, m)))); R_(k)
        o['D5_nguoi_moi_ho_moi'] = s.phu('D5', d, 'N2', 'N4', nguoi_moi=True); R_('D5_nguoi_moi_ho_moi')
        for k, fh in (('ho_60_p04', ho_p04(s.a.p04)), ('gom_tacotron_vao_ljspeech', {'tacotron-khac': 'ljspeech'})):
            q = dict(d); q['H'] = np.array([fh.get(a, fh.get(h, h)) if fh else h for a, h in zip(d['A'], d['H'])])
            if k == 'ho_60_p04' and not fh: o[k] = 'CHUA LAM: khong co tep vo_p04.py de lay bang 60 ho'; R_(k); continue
            RR = dict(s.R); RR['H'] = np.array([fh.get(a, fh.get(h, h)) if h else '' for a, h in zip(s.R['A'], s.R['H'])]); RR['ho_ten'] = sorted(set(RR['H']) - {''}); q['LS'] = lich_su(RR)['LS'][s.sach & (s.R['seg'] >= 0) & s.T['v2'][s.R['seg']]]; q['ho_ten'] = RR['ho_ten']
            o[k] = dict(so_ho=len(set(q['H'])), **s.phu(k, q, 'N2', 'N4', ban_do=chia(np.unique(q['H']), CFG['nhom'], 0))); R_(k)
        if np.isfinite(s.T['tc'][d['seg']]).any(1).mean() >= .95: O, F = s.cv('N7', d, ['N7'], ban_do=s.ban_do); o['N7-N2'] = so_cap(y, O['N7'], n2['N2'], F, hoi); R_('N7-N2')
        for k in ('32', '64'): O, F = s.cv('A3_' + k, d, ['A3_' + k], ban_do=s.ban_do); o['A3_' + k] = so_cap(y, O['A3_' + k], n2['N2'], F, hoi); R_('A3_' + k)
        c = ma(d['seg']); n = np.bincount(c); i = np.unique(c, return_index=True)[1][n >= 2]; e = loc(d, i); e['y'] = (np.bincount(c, y) / n)[n >= 2]
        O, F = s.cv('D6', e, ['D6_moc', 'D6_am'], ban_do=s.ban_do); r = np.random.default_rng(0); q = ma(e['H']); b = []
        for _ in range(CFG['lan']): j = np.repeat(np.arange(len(q)), rut(r, q).astype(int)); b.append(spearman(e['y'][j], O['D6_am'][j]) - spearman(e['y'][j], O['D6_moc'][j]))
        o['D6'] = dict(doan=len(q), Spearman_moc=spearman(e['y'], O['D6_moc']), Spearman_am=spearman(e['y'], O['D6_am']), MAE_moc=np.abs(e['y'] - O['D6_moc']).mean(), MAE_am=np.abs(e['y'] - O['D6_am']).mean(), khoang_chenh_spearman=[float(x) for x in np.nanpercentile(b, [2.5, 97.5])]); R_('D6')
        L = []
        for m in (10, 20, 30, 40):
            for r in range(5):
                O, F = s.cv('D7_%d_%d' % (m, r), d, ['N2', 'N4'], so_ho=(m, r)); hoc = co.defaultdict(list); [hoc[x['mo_hinh']].append(float(x['diem_hoc'])) for x in csv.DictReader(open(os.path.join(s.ra, 'cau_hinh_D7_%d_%d.csv' % (m, r)), encoding='utf-8'))]
                L += [dict(so_ho=m, seed=r, mo_hinh=k, AUC_hoc=np.mean(hoc[k]), AUC_thu=auc(y, O[k])) for k in O]
        s.csv('D7_duong_hoc', L); goc = auc(y, n2['N4']) - auc(y, n2['N2']); o['doi_dau_phai_neu_trong_tom_tat'] = [k for k in o if k[:2] in ('A4', 'D2', 'D3') and o[k]['chenh'] * goc < 0] + (['H0'] if s.phu('ho_truc_tuyen', d, 'N2', 'N4', .03, nghiem=False)['chenh'] * goc < 0 else []); return s.ghi('09_phu_tat_ca', o)

    # ---- phan tich loi: 5+5 cong cu, 40 doan
    def loi(s):
        d = s.d2; O, F = s.cv('ho', d, ['N2', 'N4']); y, p, A = d['y'], ep(O['N4']), d['A']; U, (th, du) = cong_cu(A, y, p); o = np.argsort(du - th); T = [dict(kieu=k, cong_cu=U[i], luot=int((A == U[i]).sum()), that=th[i], du_doan=du[i]) for k, q in (('doan cao qua', o[::-1][:5]), ('doan thap qua', o[:5])) for i in q]; s.csv('loi_cong_cu', T)
        c = ma(d['seg']); n = np.bincount(c); i = np.unique(c, return_index=True)[1]; dem = co.Counter(); khoa = {v: k for k, v in s.ix.items()}; P, Y = np.bincount(c, p) / n, np.bincount(c, y) / n; a, b = np.percentile(P, [75, 25]); H = []
        for k, m, dau in (('diem cao, khong lua duoc', (P >= a) & (Y == 0), -1), ('diem thap, lua duoc', (P <= b) & (Y == 1), 1)):
            q = np.where(m)[0]; da = 0
            for j in q[np.lexsort((dau * P[q], n[q] < 2))]:
                u = A[i[j]]
                if dem[u] < 2 and da < 20: dem[u] += 1; da += 1; H.append(dict(kieu=k, duong_dan=str(khoa[d['seg'][i[j]]]), cong_cu=u, tep=d['F'][i[j]], so_nguoi_nghe=int(n[j]), ti_le_bi_lua=Y[j], du_doan=P[j]))
        r = np.random.default_rng(0).permutation(len(H)); H = [dict(ma='D%02d' % (q + 1), **H[j]) for q, j in enumerate(r)]; s.csv('loi_40_doan_DAP_AN', H); s.csv('loi_40_doan_PHIEU_NGHE', [dict(ma=h['ma'], tim_tren_trang_goc=h['duong_dan'], **{k: '' for k in ('re', 'nhip_la', 'ngu_dieu_phang', 'phat_am_sai', 'tu_nhien', 'am_nen', 'khac')}) for h in H]); return s.ghi('10_loi', dict(doan=len(H)))

    # ---- bang 3: moi mo hinh chia theo ho, doc tu du doan da luu
    def bang3(s):
        d = s.d2; B, hc = [], {}; O, F = s.cv('ho', d, ['N2', 'N4']); th = {int(x['nhom']): float(x['ti_le_hoc']) for x in csv.DictReader(open(os.path.join(s.ra, 'cau_hinh_ho.csv'), encoding='utf-8'))}; nen = np.array([th[int(k)] for k in F]); B.append(dict(mo_hinh='M0', **chi_so(d['y'], lo(nen), F, d['A'])))
        for t in ('ho', 'loi_manh', 'boosting', 'N7', 'biet', 'A1', 'A2', 'A3_32', 'A3_64', 'A4'):
            p = os.path.join(s.ra, 'dd_%s.npz' % t)
            if os.path.exists(p):
                z = np.load(p)
                if len(z['y']) != len(d['y']) or (z['y'] != d['y']).any(): sys.exit('DUNG: %s khong khop du lieu bang 3' % p)
                for m in z.files:
                    if m[:2] == 'm_': q = []; B.append(dict(mo_hinh=m[2:], ghi_chu='CHI THAM KHAO, dung nhan cung cong cu, khong xep hang' if m == 'm_biet_cong_cu' else '', **chi_so(d['y'], z[m], z['nhom'], d['A'], q))); hc[m[2:]] = q
        p = os.path.join(s.ra, 'chi_so_phep3.csv')
        if os.path.exists(p): B += [dict(x, ghi_chu='mau co du diem MOS va may do') for x in csv.DictReader(open(p, encoding='utf-8'))]
        s.csv('bang_3_mo_hinh', B); s.ghi('11_hieu_chinh', hc)
        doc = lambda t: json.load(open(os.path.join(s.ra, t + '.json'), encoding='utf-8')) if os.path.exists(os.path.join(s.ra, t + '.json')) else {}
        J = {t: doc(t) for t in ('02_v2', '03_phep_2', '04_rq1b', '05_phep_3', '07_doan_moi', '06_rq2', '08_nam_seed', '09_phu_tat_ca')}; ba, truoc = [], True
        for ten, q, ks in (('1. V2: M4-M2', J['02_v2'].get('M4-M2'), 'M4-M2'), ('2. Ho moi: N4-N2', J['03_phep_2'].get('phep_2'), 'N4-N2'), ('3. N6-N5', J['05_phep_3'].get('phep_3'), 'N6-N5')):
            if not q: ba.append(dict(phep=ten, doc='CHUA LAM')); truoc = False; continue
            k = q.get('khoang_quyet_dinh') or [q['duoi'], q['tren']]; n = J['08_nam_seed'].get(ks, {})
            dat = bool(truoc and q['doc'] == 'DAT'); hc2 = q.get('hai_chieu'); ba.append(dict(phep=ten, cach_chia='ten cong cu' if ks == 'M4-M2' else 'ho', lich_su='truc tuyen' if ks == 'M4-M2' else 'nghiem ngat', AUC_moc=q['AUC_moc'], AUC_them=q['AUC_them'], chenh=q['chenh'], duoi=k[0], tren=k[1], chenh_tb_tung_nhom=q['chenh_tb_tung_nhom'], nam_seed_trung_binh=n.get('trung_binh'), nam_seed_nho_nhat=n.get('nho_nhat'), nam_seed_lon_nhat=n.get('lon_nhat'), nguong=q['nguong'], doc=q['doc'], dat_chinh_thuc=dat, khoang_hai_chieu_chua_0=None if not hc2 else bool(hc2[0] <= 0 <= hc2[1]), vai_tro='xac dinh' if truoc else 'chi mo ta vi phep truoc khong dat')); truoc = dat
        s.csv('bang_2_ba_phep', ba); B4 = []
        def di(ten, q):
            if isinstance(q, dict):
                for tk in ('chenh', 'ti_le_dung', 'trong_cong_cu'):
                    if tk not in q: continue
                    k = q.get('khoang_quyet_dinh') or (q.get('duoi'), q.get('tren')); B4.append(dict(thiet_lap=ten, thong_ke=tk, luot=q.get('luot'), chenh=q[tk], duoi=k[0], tren=k[1], chenh_tb_tung_nhom=q.get('chenh_tb_tung_nhom')))
                if 'khoang_chenh_spearman' in q: B4.append(dict(thiet_lap=ten, thong_ke='chenh Spearman', chenh=q['Spearman_am'] - q['Spearman_moc'], duoi=q['khoang_chenh_spearman'][0], tren=q['khoang_chenh_spearman'][1]))
                for k, v in q.items(): di(ten + '/' + k, v)
        [di(t, q) for t, q in J.items()]; s.csv('bang_4_moi_thiet_lap', B4)
        s.csv('bang_5_rq2', [dict(may_do=k, don_vi=t, so_cong_cu=q['so_cong_cu'], spearman=q['spearman'], kendall_b=q['kendall_b'], duoi=q[t][0], tren=q[t][1], co_truoc_ke_hoach=k == 'a_ml_decision') for k, q in J['06_rq2'].items() if isinstance(q, dict) and 'spearman' in q for t in ('theo_cong_cu', 'theo_ho')])


def cung_cau(y, am, F, A, seed=0):
    """S3: cap cung cau, khac cong cu, mot luot bi lua mot luot khong; ti le cap ma phan diem am thanh xep dung."""
    S = []
    for i in (lambda c: [np.where(c == k)[0] for k in np.where(np.bincount(c) > 1)[0]])(ma(F)):
        p, n = i[y[i] == 1], i[y[i] == 0]; k = A[p][:, None] != A[n]
        if k.any(): x = am[p][:, None] - am[n]; S.append((((x > 0) + .5 * (x == 0))[k].sum(), k.sum()))
    if not S: return dict(cap=0)
    S = np.array(S, float); r = np.random.default_rng(seed); b = [S[j, 0].sum() / S[j, 1].sum() for j in (r.integers(0, len(S), len(S)) for _ in range(CFG['lan']))]
    a, z = np.percentile(b, [2.5, 97.5]); return dict(cap=int(S[:, 1].sum()), cau=len(S), ti_le_dung=S[:, 0].sum() / S[:, 1].sum(), duoi=a, tren=z)


def lai_hang(x, z, nhom):
    if len(x) < 5: return [None, None]
    c = ma(nhom); ix = [np.where(c == k)[0] for k in range(c.max() + 1)]; r = np.random.default_rng(0); b = [spearman(x[j], z[j]) for j in (np.concatenate([ix[i] for i in r.integers(0, len(ix), len(ix))]) for _ in range(CFG['lan']))]
    return [float(q) for q in np.nanpercentile(b, [2.5, 97.5])]


def phuong_sai(y, X, N):
    """Tach phuong sai tuyen tinh cheo tang (Haseman-Elston): hoi quy tich phan du cua moi cap luot theo viec cung nguoi, ho, cong cu, cau, doan."""
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; C = {k: ma(v) for k, v in N.items()}; k = list(C); cap = lambda c: (lambda n: (n * (n - 1) / 2).sum())(np.bincount(c).astype(float)); M = len(y)
    P = np.array([[cap(ma(C[a] * (C[b].max() + 1) + C[b])) for b in k] for a in k]); b = np.array([(np.bincount(C[a], e) ** 2).sum() - (e ** 2).sum() for a in k]) / 2; s = np.linalg.solve(P, b); t = e.var()
    return dict(ti_le_phuong_sai={a: float(v / t) for a, v in zip(k, s)}, con_lai=float(1 - s.sum() / t), luot=M, ghi_chu='uoc luong mo-men, co the am khi phuong sai that gan 0')


def hon_hop(y, X, N, giay=2400):
    """Mo hinh hon hop logistic cua statsmodels. Loi, khong hoi tu hoac qua gio thi dung ban tuyen tinh va ghi ro."""
    try:
        import signal, scipy.sparse as sp; from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM as B
        Z, idn = [], []
        for i, v in enumerate(N.values()): c = ma(v); Z.append(sp.csr_matrix((np.ones(len(c)), (np.arange(len(c)), c)))); idn += [i] * (c.max() + 1)
        np.random.seed(0)                                                   # khoi tao VB lap lai duoc
        def het(*_): raise TimeoutError('qua %d giay' % giay)
        signal.signal(signal.SIGALRM, het); signal.alarm(giay)
        try:
            with warnings.catch_warnings(record=True) as w: warnings.simplefilter('always'); r = B(y.astype(float), X, sp.hstack(Z).tocsr(), np.array(idn)).fit_vb(fit_method='L-BFGS-B')
        finally: signal.alarm(0)
        cb = [str(q.message)[:200] for q in w]; v = np.exp(2 * np.asarray(r.vcp_mean)); t = v.sum() + np.pi ** 2 / 3
        return dict(ti_le_phuong_sai=dict(zip(N, (v / t).tolist())), canh_bao=cb, hoi_tu=not any('converge' in c for c in cb), neu_khong_hoi_tu='dung phuong_sai_tuyen_tinh trong 04_rq1b.json')
    except Exception as e: return dict(hoi_tu=False, loi=repr(e)[:300], thay_bang='phuong_sai_tuyen_tinh trong 04_rq1b.json')


def ho_p04(p):
    """Bang 60 ho cua p04: doc cac bieu thuc ngay trong vo_p04.py, khong chep tay. Tra ve dict attack_id -> ho qua lop tra cuu."""
    if not p or not os.path.exists(p): return {}
    import ast; m = re.search(r'^HO=(\[.*\])$', open(p, encoding='utf-8').read(), re.M); HO = ast.literal_eval(m.group(1))
    class Tra(dict):
        def get(s, a, md=None): return next((t for t, q in HO if re.search(q, a.lower())), a if md is not None else None)
    return Tra(_=1)


VIEC = ['kiem', 'v2', 'phep2', 'rq1b', 'phep3', 'rq2', 'moi', 'seed', 'phu_luc', 'loi', 'bang3']


def main():
    a = argparse.ArgumentParser(); a.add_argument('--vao', nargs='+', required=True, help='cac thu muc chua tep vao'); a.add_argument('--ra', required=True); a.add_argument('--viec', nargs='+', default=VIEC, choices=VIEC)
    a.add_argument('--chieu_da_kiem', action='store_true', help='da xac nhan bang giong THAT rang diem may do cao = giong that'); a.add_argument('--da_kiem_log', action='store_true', help='da doc cac dong muc 5 trong /log cua V2 va ghi lai'); a = a.parse_args(); t0 = time.time()
    tim = lambda f: next((os.path.join(v, f) for v in a.vao if os.path.exists(os.path.join(v, f))), None)
    a.tep = dict(data=tim('data.csv'), ho=tim('vo_ho.csv'), tieng=tim('tieng.npz'), du_doan=tim('vo_du_doan.npz'), loi=tim('loi.npz'), diem=tim('diem_doan.csv'), moi=tim('nhung_moi.npz'), kiem_lo=tim('nhung_kiem.npz')); a.p04 = tim('vo_p04.py')
    for k in ('data', 'ho', 'tieng', 'du_doan', 'loi'):
        if not a.tep[k]: sys.exit('DUNG: thieu tep bat buoc ' + k)
    if sha(a.tep['data']) != SHA_DATA or sha(a.tep['ho']) != SHA_HO: sys.exit('DUNG: data.csv hoac vo_ho.csv khac ban da khoa')
    may = MaySK(); import sklearn; os.makedirs(a.ra, exist_ok=True)
    ph = dict(ma=sha(os.path.abspath(__file__)), tep={k: sha(v) if v else None for k, v in a.tep.items()}, python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, scipy=__import__('scipy').__version__, vo_p04=sha(a.p04) if a.p04 else None, cau_hinh=CFG, luoi=CS, luoi_gb=GB, lenh=sys.argv, gio=time.strftime('%Y-%m-%d %H:%M:%S')); p = os.path.join(a.ra, 'phien.json')
    if os.path.exists(p):
        cu = json.load(open(p, encoding='utf-8'))
        if any(cu.get(k) != ph[k] for k in ('ma', 'tep', 'numpy', 'sklearn', 'scipy', 'vo_p04')): sys.exit('DUNG: ma, tep vao hoac thu vien da doi so voi lan truoc; dung thu muc --ra moi')
    json.dump(ph, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    R = doc_luot(a.tep['data'], a.tep['ho']); assert int((R['trong_bang'] & R['lan_dau']).sum()) == 19305, 'so luot sach khac 19.305'
    T, ix, _ = doc_dac_trung(a.tep); L = Lan(a, may, R, T, ix, ghep(R, ix)); hl = L.kiem()
    if not hl['hop_le']: sys.exit('DUNG (muc 5): V2 khong hop le ve ky thuat, chua xem AUC.')
    if not a.da_kiem_log: sys.exit('DUNG (muc 5): doc /log cua V2 truoc (dong hong, XONG VO2), ghi lai, roi chay voi --da_kiem_log')
    nk = open(os.path.join(a.ra, 'nhat_ky_viec.csv'), 'a', encoding='utf-8'); hong = 0
    con = [v for v in a.viec if v != 'kiem']
    for v in (['v2'] if con else []) + [v for v in con if v != 'v2']:   # tai tao V2 luon chay truoc (muc 19)
        t = time.time()
        try: getattr(L, v)(); kq = 'xong'
        except Exception as e:
            import traceback; traceback.print_exc(); kq = 'LOI ' + repr(e)[:200].replace(',', ';'); hong += 1
            if v == 'v2': sys.exit('DUNG (muc 19): buoc tai tao V2 loi, khong chay phep nao sau do')
        nk.write('%s,%s,%.0f,%s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), v, time.time() - t, kq)); nk.flush()
    try: import resource; bn = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError: bn = None
    print('XONG phan_tich', round(time.time() - t0), 'giay, bo nho GB', bn, '| viec loi:', hong, flush=True); sys.exit(1 if hong else 0)


if __name__ == '__main__': main()
