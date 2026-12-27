"""kiem_thu.py - kiem ma bang du lieu gia lap, khong mang, khong so that nao ve am thanh.
Chay: python -X utf8 kiem_thu.py [1 2 3 4 5 6 7]     Tu dung sklearn neu co (Kaggle), khong co thi dung ban numpy."""
import collections as co, csv, io, os, sys, tempfile, time, types, urllib.request as u
import numpy as np
O_DAY = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, O_DAY)
import phan_tich as P, trich_diem as TD

GOC = os.path.dirname(O_DAY); tim = lambda *f: next((p for p in f if os.path.exists(p)), None)
F_HO = tim(os.path.join(O_DAY, 'vo_ho.csv'), os.path.join(GOC, 'khai_tu', 'vo_ho.csv')); F_DATA = tim(os.path.join(O_DAY, 'data.csv'), os.path.join(GOC, 'du_lieu', 'gionggia', 'data.csv'))
F_P04 = tim(os.path.join(O_DAY, 'vo_p04.py'), os.path.join(GOC, 'khai_tu', 'vo_p04.py'))
try: MAY = P.MaySK()
except ImportError: MAY = P.MayNP()
im = lambda *a, **k: None; HONG = []


def dung(ten, dk, them=''):
    print('  [%s] %s %s' % ('DAT ' if dk else 'HONG', ten, them), flush=True); HONG.extend([] if dk else [ten])


# ------------------------------------------------------------------ du lieu gia lap
def gia_lap(thu_muc, tin_hieu, seed=0, nguoi=220, bo_qua_doan_moi=False):
    """Ten cong cu va bang ho that; nguoi, cau, nhan, dac trung deu gia. tin_hieu: he so cua chieu am thanh dung cho MOI ho."""
    r = np.random.default_rng(seed); ho = list(csv.DictReader(open(F_HO, encoding='utf-8'))); A = [h['attack_id'] for h in ho if h['attack_id'] != 'OpenVoiceV2']; cau = ['jane_eyre_%02d_f%06d.wav' % (i % 9, i) for i in range(500)] + ['skyisland_%02d_f%06d.wav' % (i % 9, i) for i in range(300)]
    muc = {a: r.normal(0, .5) for a in A}; vec = {a: r.normal(0, 1, 40) for a in A}; E = {}; H = []; tram = lambda a: a.replace(' ', '_')
    for g in range(nguoi):
        de = r.normal(0, .6)
        for n in range(1, int(r.integers(8, 34))):
            f = str(r.choice(cau)); x = r.random()
            if x < .3: H.append(['u%04d' % g, n, f, 'LJSpeech', 'real', 'real' if r.random() < .7 else 'fake', 'real']); continue
            if x < .36: H.append(['u%04d' % g, n, f, str(r.choice(['dev01-xttsv2-full', 'ASVSpoof5_A01', 'InTheWild'])), 'fake', 'real' if r.random() < .3 else 'fake', 'fake']); continue
            a = str(r.choice(A)); k = 'fake/en/%s/%s' % (tram(a), f)
            if k not in E: z = r.normal(); E[k] = np.r_[z, z + r.normal(0, .3, 11), vec[a][12:] + r.normal(0, .5, 28)]   # tin hieu trai 12 chieu: neu chi 1 chieu thi PCA bo mat (da do: R2 0,023)
            s = -1 + de + muc[a] + tin_hieu * E[k][0]; H.append(['u%04d' % g, n, f, a, 'fake', 'real' if r.random() < 1 / (1 + np.exp(-s)) else 'fake', 'real' if r.random() < .1 else 'fake'])
    H.append(H[-1][:1] + [99] + H[-1][2:])                                # mot luot nghe lai
    r2 = [H[i] for i in r.permutation(len(H))]
    with open(os.path.join(thu_muc, 'data.csv'), 'w', newline='', encoding='utf-8') as f: w = csv.writer(f); w.writerow('uid rounds_played filename attack_id true_label user_decision ml_decision'.split()); w.writerows(r2)
    ks = [list(E)[i] for i in r.permutation(len(E))]; n1 = int(.8 * len(ks)); L = r.uniform(1, 9, len(ks)); sr = r.choice([16000., 22050., 24000.], len(ks)); e = np.array([E[k] for k in ks])
    np.savez(os.path.join(thu_muc, 'tieng.npz'), k=ks[:n1], L=L[:n1], s=sr[:n1], e=e[:n1]); np.savez(os.path.join(thu_muc, 'nhung_moi.npz'), k=ks[n1:], L=L[n1:], s=sr[n1:], e=e[n1:])
    np.savez(os.path.join(thu_muc, 'loi.npz'), k=ks, e=r.normal(0, 1, (len(ks), 24)), chu=np.abs(r.normal(20, 5, (len(ks), 6))), co_loi=np.ones(len(ks), bool), L_meta=L)
    with open(os.path.join(thu_muc, 'diem_doan.csv'), 'w', newline='', encoding='utf-8') as f: w = csv.writer(f); w.writerow(TD.COT); w.writerows([k, 'ok', L[i], sr[i], r.normal(3, 1), r.normal()] + (['nan'] + r.normal(0, 1, 11).tolist() if i % 9 == 0 else r.normal(0, 1, 12).tolist()) for i, k in enumerate(ks))
    return dict(data=os.path.join(thu_muc, 'data.csv'), ho=F_HO, **{t: os.path.join(thu_muc, f) for t, f in dict(tieng='tieng.npz', loi='loi.npz', diem='diem_doan.csv', moi='nhung_moi.npz').items()})


def mo(tep):
    R = P.doc_luot(tep['data'], tep['ho']); T, ix, _ = P.doc_dac_trung(tep); R['seg'] = P.ghep(R, ix); return R, T, ix


nho = lambda: P.CFG.update(am=8, loi=4, lan=200, lan_v2=100)


# ------------------------------------------------------------------ 1. chi so
def t1():
    r = np.random.default_rng(0); y = r.integers(0, 2, 60); s = r.integers(0, 9, 60).astype(float); w = r.integers(0, 4, 60)
    tho = lambda y, s: np.mean([(a > b) + .5 * (a == b) for a in s[y == 1] for b in s[y == 0]]); j = np.repeat(np.arange(60), w)
    dung('AUC khop dem tung cap, co hang bang nhau', abs(P.auc(y, s) - tho(y, s)) < 1e-12); dung('AUC trong so = nhan ban dong', abs(P.auc(y, s, w) - tho(y[j], s[j])) < 1e-12)
    dung('PR-AUC tinh tay', abs(P.pr_auc(np.array([1, 0, 1, 0]), np.array([4., 3, 2, 1])) - (1 + 2 / 3) / 2) < 1e-12); dung('Spearman, Kendall tau-b tinh tay', abs(P.spearman(np.array([1, 2, 3.]), np.array([1, 3, 2.])) - .5) < 1e-12 and abs(P.kendall_b([1, 2, 3, 3], [1, 2, 2, 3]) - 4 / 5) < 1e-12)
    yy = np.tile(np.r_[np.ones(20), np.zeros(20)], 2).astype(int); dd = np.r_[np.ones(20), np.zeros(20), np.zeros(20), np.ones(20)]; AA = np.repeat(['a', 'b'], 40); W = P.TrongCongCu(yy, dd, AA); hh = np.repeat([2., 1.], 40)
    dung('W1: ho rut 2 lan thi so cap nhan 2, khong nhan 4', abs(W(np.ones(80), hh) - 2 / 3) < 1e-12 and abs(W() - .5) < 1e-12); dung('khoang co NaN thi khong ket luan', P.doc_ket_qua(.04, np.nan, np.nan, .03) == 'KHONG TINH DUOC')
    dung('bang doc muc 15', [P.doc_ket_qua(*x, .03)[:9] for x in ((.04, .01, .07), (.02, .01, .03), (.04, -.01, .09), (.01, -.01, .02), (-.03, -.05, -.01))] == ['DAT', 'Loi nho, ', 'Khong ket', 'Khoang ch', 'Them am t'])
    n = P.MayNP(); X = r.normal(0, 1, (400, 5)); z = (r.random(400) < P.ep(X[:, 0] - .5)).astype(int); f, c = n.hoc('lr', X, z, .1, 0); p = f(X); b = np.linalg.lstsq(np.c_[np.ones(400), X], P.lo(p), rcond=None)[0]; dung('logistic numpy: dao ham = 0', np.abs(.1 * X.T @ (p - z) + b[1:]).max() < 1e-6 and abs((p - z).sum()) < 1e-6 and c == 0)
    if MAY.ten == 'sklearn': dung('logistic sklearn = numpy', np.abs(MAY.hoc('lr', X, z, .1, 2000)[0](X) - p).max() < 1e-3)
    g = np.repeat(np.arange(200), 4); h = np.tile(np.arange(80), 10); e = r.normal(0, 1, 200)[g] + r.normal(0, .5, 80)[h] + r.normal(0, 1, 800); v = P.phuong_sai(e, np.ones((800, 1)), dict(a=g, b=h))['ti_le_phuong_sai']; dung('tach phuong sai cheo tang ra lai so da dat (0,44 va 0,11)', abs(v['a'] - .444) < .12 and abs(v['b'] - .111) < .09, str({k: round(x, 2) for k, x in v.items()}))


# ------------------------------------------------------------------ 2. so da biet cua p04 tren data.csv that (KHONG co am thanh)
def t2():
    if not F_DATA: print('  (bo qua: khong co data.csv)'); return
    dung('SHA-256 data.csv va vo_ho.csv', P.sha(F_DATA) == P.SHA_DATA and P.sha(F_HO) == P.SHA_HO); R = P.doc_luot(F_DATA, F_HO); m = R['trong_bang'] & R['lan_dau']; y = R['y'][m]
    dem = (int(m.sum()), len(set(zip(R['A'][m], R['F'][m]))), len(set(R['A'][m])), len(set(R['H'][m])), len(set(R['G'][m])), int(y.sum()), len(set(R['G'][R['luot_trung']])), int((m & R['luot_trung']).sum())); dung('19.305 luot, 15.479 doan, 100 cong cu, 54 ho, 1.758 nguoi, 5.626 bi lua, 47 nguoi trung luot (498 luot)', dem == (19305, 15479, 100, 54, 1758, 5626, 47, 498), str(dem))
    a = co.defaultdict(lambda: [0, 0]); tq = []                                 # chep dung cach tinh cua vo2.py dong 21-22
    for g, v in zip(R['G'], R['y']): b = a[g]; tq.append(((b[0] + 3 * .43) / (b[1] + 3), b[1])); b[0] += v; b[1] += 1
    tq = np.array(tq); X = P.quen(R, set()); dung('lich su truc tuyen = vo2.py', np.allclose(X, np.c_[P.lo(tq[:, 0]), P.lo(tq[:, 0]) * np.minimum(tq[:, 1], 20) / 20, np.log1p(tq[:, 1])]))
    k = P.auc(y, X[m, 0]); dung('AUC thoi quen chi luot truoc, p04 bao 0,547', abs(k - .547) < .003, '%.4f' % k)
    P.CFG['lan'] = 2000; U, (ng, mm) = P.cong_cu(R['A'][m], y, R['may'][m]); k = P.lai_hang(ng, mm, U); s = P.spearman(ng, mm); dung('RQ2(a) da biet truoc: 54 cong cu, 0,54 [0,32; 0,70], 20 cong cu may = 0', len(U) == 54 and abs(s - .54) < .011 and abs(k[0] - .32) < .03 and abs(k[1] - .70) < .03 and (mm == 0).sum() == 20, '%.3f [%.3f; %.3f]' % (s, *k))
    fh = P.ho_p04(F_P04); dung('bang ho cua p04 doc tu vo_p04.py: 60 ho', len({fh.get(x, x) for x in set(R['A'][m])}) == 60 if fh else False, str(len({fh.get(x, x) for x in set(R['A'][m])})) if fh else 'khong co tep')


# ------------------------------------------------------------------ 3. ro ri: doi nhan bi cam thi dac trung va du doan khong duoc doi
def t3():
    nho(); tm = tempfile.mkdtemp(prefix='vo_kt_'); R, T, ix = mo(gia_lap(tm, .5)); d = P.bang(R, T, (R['seg'] >= 0) & R['lan_dau']); f = P.chia(np.unique(d['H']), 10, 0); F = np.array([f[h] for h in d['H']]); giu = {h for h in f if f[h] == 0}
    dung('chia 10 nhom theo ho: khong ho nao o hai nhom', all(len(set(F[d['H'] == h])) == 1 for h in f)); v, t = np.where(F == 0)[0], np.where(F != 0)[0]
    # (a) lat MOI quyet dinh cua ho giu lai (ca voi luot dev01-xtts neu ho xtts bi giu): dac trung nghiem ngat y nguyen, truc tuyen thi doi
    def lat(R, m): Q = dict(R); Q['y'] = np.where(m, 1 - R['y'], R['y']); Q.update(P.lich_su(Q)); return Q
    giu_x = {'xtts', 'bark'}; Rx = lat(R, np.isin(R['H'], list(giu_x)) | (R['A'] == 'dev01-xttsv2-full')); t0 = np.where(~np.isin(R['H'], list(giu_x)) & R['trong_bang'])[0]
    dung('lich su nghiem ngat: lat nhan ho giu lai (ca dev01-xtts), moi dac trung y nguyen', np.array_equal(P.quen(R, giu_x, t0), P.quen(Rx, giu_x, t0))); dung('  doi chung: lich su truc tuyen CO doi', not np.allclose(P.quen(R, set()), P.quen(Rx, set())))
    # (b) lat luot hien tai va moi luot sau: khong doi
    n = R['n']; moc = 6; S = lat(R, n >= moc); i = n <= moc; dung('chi luot truoc: lat luot thu 7 tro di, dac trung luot 1-7 y nguyen', np.array_equal(R['LS'][i], S['LS'][i])); dung('  doi chung: luot sau CO doi', not np.array_equal(R['LS'][~i], S['LS'][~i])); dung('so luot da choi van dem du', np.array_equal(P.quen(R, giu_x)[:, 2], np.log1p(n)))
    tay = [sum(1 for j in range(len(n)) if R['G'][j] == R['G'][q] and n[j] < n[q] and R['H'][j] not in giu_x and R['A'][j] != 'dev01-xttsv2-full') for q in range(0, len(n), 97)]; bo = np.array([h in giu_x for h in R['ho_ten']] + [False]); dung('so luot trong lich su = dem tay', tay == R['LS'][::97][:, ~bo, 0].sum(1).tolist())
    # (c) ca duong ong: lat nhan tap thu + sua am thanh cua cau trung -> du doan nhom 0 y nguyen
    ten = ['N2', 'N4']; a = P.chay(MAY, d, ten, nhom_chay=[0], noi=im); Q = lat(R, np.isin(R['H'], list(giu)) | ((R['A'] == 'dev01-xttsv2-full') & ('xtts' in giu))); q = P.bang(Q, T, (R['seg'] >= 0) & R['lan_dau']); b = P.chay(MAY, q, ten, nhom_chay=[0], noi=im)
    dung('ca duong ong: lat het nhan nhom thu, du doan nhom do y nguyen', all(np.array_equal(a['O'][m][v], b['O'][m][v]) for m in ten)); c1, c2 = (P.chay(MAY, x, ten, nhom_chay=[0], nghiem=False, noi=im) for x in (d, q)); dung('  doi chung: lich su truc tuyen thi du doan CO doi', not np.allclose(c1['O']['N2'][v], c2['O']['N2'][v]))
    cung = np.isin(d['F'], d['F'][v]) & (F != 0); e = dict(d); e['y'] = np.where(cung, 1 - d['y'], d['y']); g = P.chay(MAY, e, ten, nhom_chay=[0], noi=im); dung('bo cau trung: lat nhan %d luot hoc cung cau, du doan y nguyen' % cung.sum(), cung.sum() > 0 and all(np.array_equal(a['O'][m][v], g['O'][m][v]) for m in ten))
    g2 = P.chay(MAY, e, ten, nhom_chay=[0], bo_cau=False, noi=im); g1 = P.chay(MAY, d, ten, nhom_chay=[0], bo_cau=False, noi=im); dung('  doi chung: khong bo cau thi CO doi', not np.allclose(g1['O']['N4'][v], g2['O']['N4'][v]))
    # (d) chuan hoa, PCA khong nhin tap thu
    T2 = dict(T); T2['e'] = T['e'].copy(); sv = np.setdiff1d(d['seg'][v], d['seg'][t]); T2['e'][sv] += 1000; d2 = dict(d, T=T2); dung('chuan hoa va PCA chi khop tren tap hoc', np.array_equal(P.khoi(MAY, d, 'am', t, giu)[t], P.khoi(MAY, d2, 'am', t, giu)[t]))
    # (e) bao dong phai keu
    for ten_, dk in (('trung ho', dict(t=np.r_[t, v[:1]], v=v[1:], theo_ho=True, bo_cau=False, giu=giu, nghiem=False)), ('trung cau', dict(t=t, v=v, theo_ho=True, bo_cau=True, giu=giu, nghiem=True)), ('lich su chua bo ho', dict(t=t, v=v, theo_ho=True, bo_cau=False, giu=set(), nghiem=True))):
        try: P.kiem_ro(d, **dk); keu = False
        except AssertionError: keu = True
        dung('bao dong ro ri keu khi ' + ten_, keu)
    x = P.chay(MAY, d, ['N2'], nguoi_moi=True, nhom_chay=[0], noi=im); dung('D5 cham du moi luot cua nhom', np.isfinite(x['O']['N2'][v]).all())


# ------------------------------------------------------------------ 4. nhan xao tron: chenh AUC quanh 0; tin hieu that: thay duoc
def t4():
    nho(); tm = tempfile.mkdtemp(prefix='vo_kt_'); R, T, ix = mo(gia_lap(tm, .5, seed=1)); m = (R['seg'] >= 0) & R['lan_dau']; D = []
    def mot(R): d = P.bang(R, T, m); r = P.chay(MAY, d, ['N2', 'N4'], noi=im); y = d['y']; return P.auc(y, r['O']['N4']) - P.auc(y, r['O']['N2']), P.theo_nhom(y, r['O']['N4'], r['F']) - P.theo_nhom(y, r['O']['N2'], r['F']), P.auc(y, r['O']['N4'])
    a = mot(R); dung('co tin hieu chung cho moi ho: chenh > 0,05', a[0] > .05, 'chenh %.3f, AUC %.3f' % (a[0], a[2])); r = np.random.default_rng(0); q = np.where(R['trong_bang'])[0]
    for _ in range(25): Q = dict(R); Q['y'] = R['y'].copy(); Q['y'][q] = R['y'][r.permutation(q)]; Q.update(P.lich_su(Q)); D.append(mot(Q))
    D = np.array(D); g, s = D[:, 0].mean(), D[:, 0].std(ddof=1) / 5; dung('nhan xao tron 25 lan: chenh trung binh quanh 0', abs(g) < 3 * s and abs(g) < .01, 'gop %.4f (sai so chuan %.4f), tung nhom %.4f, AUC N4 %.3f, tung lan %s' % (g, s, D[:, 1].mean(), D[:, 2].mean(), np.round(D[:, 0], 3).tolist()))


# ------------------------------------------------------------------ 5. chay het moi viec cua phan_tich tren tep gia
def kiem_dem(L, a):
    try: L.cv('ho', L.d2, ['N2', 'N4'], nghiem=False); keu = False
    except SystemExit: keu = True
    dung('bo nho dem bi tu choi khi doi cach tinh lich su', keu); H = list(csv.DictReader(open(os.path.join(a.ra, 'loi_40_doan_DAP_AN.csv'), encoding='utf-8'))); dung('moi cong cu toi da 2 doan trong phieu nghe', max(co.Counter(h['cong_cu'] for h in H).values()) <= 2)


def t5():
    if '--nhe' in sys.argv or MAY.ten != 'sklearn': P.CS[:] = [.003, .03]      # may khong sklearn: luoi nho cho nhanh, van qua du nhanh ma
    nho(); tm = tempfile.mkdtemp(prefix='vo_kt_'); tep = gia_lap(tm, .4, seed=2, nguoi=900); R, T, ix = mo(tep); d = P.bang(R, T, (R['seg'] >= 0) & np.array([i >= 0 and T['v2'][i] for i in R['seg']])); z = P.chay(MAY, d, ['M1', 'M2', 'M3', 'M4'], theo_ho=False, nghiem=False, bo_cau=False, it=300, noi=im)['O']
    tep['du_doan'] = os.path.join(tm, 'vo_du_doan.npz'); np.savez(tep['du_doan'], y=d['y'], A=d['A'], G=d['G'], thoi_quen=z['M1'], moc_quen_do_dai_loi=z['M2'], chi_am_thanh=z['M3'], am_thanh_moc=z['M4'], may_do_san_co=d['may'].astype(float)); P.CFG['doan_v2'] = int(T['v2'].sum())
    for co_diem in (False, True):
        a = types.SimpleNamespace(ra=os.path.join(tm, 'ra_%s' % co_diem), tep=dict(tep, **({} if co_diem else dict(diem=None, moi=None))), p04=F_P04, da_kiem_log=True); R = P.doc_luot(tep['data'], tep['ho']); T, ix, _ = P.doc_dac_trung(a.tep); L = P.Lan(a, MAY, R, T, ix, P.ghep(R, ix)); L.ghi_cu = L.ghi; KQ = {}
        def ghi(ten, o, KQ=KQ, a=a): __import__('json').dump(o, open(os.path.join(a.ra, ten + '.json'), 'w'), default=float); KQ[ten] = o; return o
        L.ghi = ghi; cu = P.chay; P.chay = lambda *x, **k: cu(*x, **dict(k, noi=im)); t0 = time.time(); so = sys.stdout
        for v in (['kiem', 'v2', 'phep2', 'phep3', 'rq2', 'moi'] if not co_diem else P.VIEC):
            sys.stdout = io.StringIO(); loi = None
            try: getattr(L, v)()
            except Exception as e: import traceback; loi = traceback.format_exc()[-900:]
            finally: sys.stdout = so
            dung('viec %s (%s tep diem)' % (v, 'co' if co_diem else 'khong'), loi is None, loi or '%.0f giay' % (time.time() - t0))
        P.chay = cu
        if not co_diem: dung('thieu tep diem: phep 3, RQ2b, doan moi ghi CHUA LAM', KQ['05_phep_3'].get('chua_lam') and 'CHUA LAM' in str(KQ['06_rq2']['b_diem_mem']) and KQ['07_doan_moi'].get('chua_lam'))
        else: t = [x for x in os.listdir(a.ra) if x.endswith('.csv') and x.startswith('bang')]; dung('du bang 1 den 5', len(t) == 5, str(sorted(t))); kiem_dem(L, a); x = list(csv.DictReader(open(os.path.join(a.ra, 'loi_40_doan_PHIEU_NGHE.csv'), encoding='utf-8'))); dung('phieu nghe giau diem va nhan', len(x) > 0 and not {'du_doan', 'ti_le_bi_lua', 'kieu'} & set(x[0]), '%d doan' % len(x))


# ------------------------------------------------------------------ 6. trich_diem: phan khong can mang
def t6():
    BI_MAT = 'gia_token'; m = TD.Mang(BI_MAT); r = m.yeu_cau(TD.HF + 'x'); h = TD.ChuyenHuong(); di = lambda n, r=r: h.redirect_request(r, None, 302, '', {}, n)
    dung('token chi gan cho https://huggingface.co', r.get_header('Authorization') == 'Bearer ' + BI_MAT and not any(m.yeu_cau(x).has_header('Authorization') for x in ('https://github.com/a', 'http://huggingface.co/a', 'https://huggingface.co.xau.com/a', 'https://xhuggingface.co/a', 'https://huggingface.co@xau.com/a')))
    dung('chuyen huong ra CDN thi mat token, trong nha thi giu', not di('https://cdn-lfs.hf.co/a').has_header('Authorization') and not di('http://huggingface.co/a').has_header('Authorization') and di(TD.HF + 'b').has_header('Authorization') and not di(TD.HF + 'b', di('https://cdn-lfs.hf.co/a')).has_header('Authorization'))
    b = 'path|original_file|duration|transcript\n./fake/en/x/a_f000001.wav|o.wav|2.50|Then Mr. Hale said, "I don\'t know Paris in 1850." Margaret left.\n'.encode(); o = TD.doc_meta(b); x, L = o['a_f000001.wav']; c = TD.so_chu(x); dung('doc meta.csv, dem loi manh', L == 2.5 and c[0] == len(x) and c[1] == sum(q in ',.;:?!"' for q in x) and c[4] == 4 and c[5] == 3, str(c) + ' ten rieng: Mr, Hale, Paris'); dung('loi rong khong vo', TD.so_chu('') == [0, 0, 0, 0., 0, 0])
    t = np.arange(48000) / 16000; xung = lambda f: sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 12)); r = np.random.default_rng(0)
    for f in (90, 130, 220, 300): k = TD.dac_trung(xung(f) * .2, 24000); dung('F0 %d Hz' % f, abs(k[0] - 12 * np.log2(f / 55)) < .3 and k[2] > .95 and k[11] == 24000, 'ra %.1f Hz, huu thanh %.2f' % (55 * 2 ** (k[0] / 12), k[2]))
    k = TD.dac_trung(r.normal(0, .1, 48000), 16000); dung('on trang: vo thanh, pho phang, 50% nang luong tren 4 kHz', k[2] < .05 and k[9] > .4 and abs(k[10] - .5) < .03 and abs(k[6] - 4000) < 150, 'huu thanh %.2f phang %.2f' % (k[2], k[9])); x = xung(150) * .2; x[16000:32000] = 0; k = TD.dac_trung(x, 16000); dung('mot quang lang 1 giay trong 3 giay', abs(k[4] - 1 / 3) < .03 and abs(k[5] - 1 / 3) < .01, str([round(q, 2) for q in k[4:6]])); dung('im lang, tep rat ngan khong vo', len(TD.dac_trung(np.zeros(16000), 16000)) == 12 and len(TD.dac_trung(np.zeros(100), 16000)) == 12)
    dung('may do: cat hoac lap toi 64.600 mau', len(TD.lap(np.arange(1e5))) == 64600 and TD.lap(np.arange(1000))[1000] == 0); dung('dau ra ONNX: 2 lop lay that tru gia, 1 so giu nguyen, khac thi dung', TD.diem_do([np.array([[1., 3.]])]) == 2 and TD.diem_do([np.zeros((1, 160)), np.array([.7])]) == .7)
    try: TD.diem_do([np.zeros((1, 5))]); k = False
    except ValueError: k = True
    dung('  dau ra la thi bao loi', k); rg = np.random.default_rng(0); K = ['p%02d' % i for i in range(50)]; p1 = [K[i] for i in rg.permutation(50)]; dung('hat giong chon doan on dinh', p1 == [K[i] for i in np.random.default_rng(0).permutation(50)])


# ------------------------------------------------------------------ 7. trich_diem: chay tron luong voi may chu, torch va mo hinh GIA
def t7():
    import contextlib, hashlib, json, types as ty
    class X(np.ndarray):                                                        # vua du cac phep torch ma trich_diem dung
        def to(s, *_): return s
        cpu = float = to
        def numpy(s): return np.asarray(s)
        def abs(s): return np.abs(s)
        def std(s, d=None, unbiased=False): return np.asarray(s).std(d).view(X)
        def __getitem__(s, i): return np.asarray(s)[i].view(X) if isinstance(np.asarray(s)[i], np.ndarray) else np.asarray(s)[i]
    v = lambda x: np.asarray(x).view(X); goi = []
    class Mo:
        config = ty.SimpleNamespace(_commit_hash='gia')
        def to(s, *_): return s
        eval = to
        def __call__(s, x=None, sr=None, output_hidden_states=None, **k):
            if 'ids' in k: return ty.SimpleNamespace(last_hidden_state=v(np.repeat(k['ids'][..., None], 24, 2).astype(float)))
            if sr: goi.append(x.shape); assert x.shape[0] == 1 and x.shape[1] <= 128000; return v(np.asarray(x).std(1))
            n = x.shape[1] // 320; h = v(np.repeat(np.asarray(x)[:, :n * 320].reshape(len(x), n, 320).std(2)[..., None], 6, 2)); return ty.SimpleNamespace(hidden_states=[h, h, h])
    class Bo(dict): attention_mask = property(lambda s: v(s['mat_na']))
    F_ = ty.SimpleNamespace(pad=lambda x, p: v(np.pad(np.asarray(x), p))); to = ty.ModuleType('torch'); to.__dict__.update(__version__='gia', tensor=v, stack=lambda L: v(np.stack(L)), cat=lambda L: v(np.concatenate(L)), cuda=ty.SimpleNamespace(is_available=lambda: False), set_num_threads=im, manual_seed=im, inference_mode=contextlib.nullcontext, nn=ty.SimpleNamespace(functional=F_))
    tam_goc = tempfile.mkdtemp(prefix='vo_kt_')
    def hub(*a_, **k): p = os.path.join(os.environ['TORCH_HOME'], 'c'); os.makedirs(p, exist_ok=True); open(os.path.join(p, TD.MOS_TEP), 'wb').write(b'x' * 400); assert 'HF_TOKEN' not in os.environ; return Mo()
    to.hub = ty.SimpleNamespace(load=hub); ta = ty.ModuleType('torchaudio'); ta.__version__ = 'gia'; ta.functional = ty.SimpleNamespace(resample=lambda x, a_, b_: v(np.interp(np.arange(0, len(x), a_ / b_), np.arange(len(x)), np.asarray(x))))
    tf = ty.ModuleType('transformers'); tk = lambda X_, **k: Bo(ids=np.array([[len(x), 1, 0] for x in X_]), mat_na=np.array([[1, 1, 0]] * len(X_))); tf.AutoModel = ty.SimpleNamespace(from_pretrained=lambda n: Mo()); tf.AutoTokenizer = ty.SimpleNamespace(from_pretrained=lambda n: tk)
    so = ty.ModuleType('soundfile'); so.__version__ = 'gia'
    def doc(p, **k):
        b = open(p, 'rb').read(); assert b[:3] == b'WAV'; x = np.frombuffer(b[8:], np.float32); return np.stack([x, x], 1), 24000
    so.read = doc; on = ty.ModuleType('onnxruntime'); on.__version__ = 'gia'; on.get_available_providers = lambda: ['CPUExecutionProvider']; cong = ty.SimpleNamespace(name='x', shape=[1, 64600])
    class Ses:
        def __init__(s, *a_, **k): pass
        get_inputs = lambda s: [cong]; get_outputs = lambda s: [cong]; get_providers = lambda s: ['CPUExecutionProvider']
        def run(s, _, d_): assert d_['x'].shape == (1, 64600) and d_['x'].dtype == np.float32; return [np.array([[0., float(d_['x'].std())]])]
    on.InferenceSession = Ses; giu = {n: sys.modules.get(n) for n in ('torch', 'torchaudio', 'transformers', 'soundfile', 'onnxruntime')}; sys.modules.update(torch=to, torchaudio=ta, transformers=tf, soundfile=so, onnxruntime=on)
    # may chu gia: 6 cong cu, 60 doan moi cong cu
    r = np.random.default_rng(0); T6 = ['MeloTTS', 'kokoro', 'suno_bark', 'Voxtream', 'e2-tts', 'Mars5']; tep = {'fake/en/%s/b_%02d_f%06d.wav' % (t, i % 9, i): b'WAVx0000' + r.normal(0, .1, int(r.integers(9000, 26000))).astype(np.float32).tobytes() for t in T6 for i in range(60)}; hong_ = sorted(tep)[5]; tep[hong_] = b'hong' + tep[hong_][4:]
    dl = 'uid,rounds_played,filename,attack_id,true_label,user_decision,ml_decision\n' + ''.join('u%d,1,%s,%s,fake,real,fake\n' % (i, k.split('/')[-1], k.split('/')[-2]) for i, k in enumerate(sorted(tep))) + 'u0,2,mat.wav,kokoro,fake,real,fake\n'
    sh = TD.GHIM + '0' * 32; MAIN = [sh]; tai = co.Counter()
    class M(TD.Mang):
        def mo(s, url, lan=6):
            p = url[len(TD.HF):]; b, h = None, {}
            if p == TD.DATA: b = dl.encode()
            elif p == 'api/' + TD.DS: b = json.dumps(dict(sha=MAIN[0], lastModified='x')).encode()
            elif '/commits/main' in p: b = json.dumps([dict(id=MAIN[0]), dict(id=sh)] if p.endswith('=0') else []).encode()
            elif '/tree/' in p:
                assert '/tree/' + sh in p; g = p.split('/tree/' + sh + '/')[1].split('?')[0]
                if g == 'fake/en': b = json.dumps([dict(path='fake/en/' + t, type='directory') for t in T6]).encode()
                else: L = sorted(k for k in tep if k.startswith(g + '/')); q2 = 'trang2' in p; b = json.dumps([dict(path=k, size=len(tep[k]), type='file') for k in (L[40:] if q2 else L[:40])]).encode(); h = {} if q2 else {'Link': '<%sapi/%s/tree/%s/%s?trang2>; rel="next"' % (TD.HF, TD.DS, sh, g)}
            elif p.endswith('meta.csv'): g = p.split(sh + '/')[1][:-9]; b = ('path|transcript|duration\n' + ''.join('./%s|Hello Mr. Hale.|1.0\n' % k for k in tep if k.startswith(g + '/'))).encode()
            elif p.endswith('.onnx'): assert TD.DO_SHA in p; b = b'o' * 1000
            elif p.endswith('.wav'): k = p.split(sh + '/')[1]; b = tep[k]; tai[k] += 1
            if b is None: s.hong.append((p, '404')); return None, None
            s.cong(len(b)); return b, h
    cu = {k: getattr(TD, k) for k in ('Mang', 'SHA_DATA', 'GB_V2', 'SO_DOAN', 'SO_V2')}; TD.Mang, TD.SHA_DATA = M, hashlib.sha256(dl.encode()).hexdigest(); TD.GB_V2 = .8 * sum(map(len, tep.values())); K = set(tep) | {'fake/en/kokoro/mat.wav'}; V2, moi = TD.cat_v2(K, {k: len(b) for k, b in tep.items()}); TD.SO_DOAN, TD.SO_V2 = len(tep), len(V2)
    P_ = sorted(tep); P_ = [P_[i] for i in np.random.default_rng(0).permutation(len(P_))]; cs = np.cumsum([len(tep[p]) for p in P_]); dung('chon doan V2 = dong 38 cua vo2.py', V2 == P_[:int((cs < TD.GB_V2).sum())] and V2 + moi == P_)
    M.du = lambda s, n: n > 1e8 or s.tong + n <= s.tran                        # bo qua uoc luong co mo hinh that, chi thu tran voi tep tieng
    def goi_(ra, *them, tam=None):
        os.environ['HF_TOKEN'] = 'gia_token'; av, sys.argv, so_ = sys.argv, ['x', '--ra', ra, '--tam', tam or os.path.join(tam_goc, 'tam'), *them], sys.stdout; sys.stdout = b = io.StringIO(); e = None
        try: TD.main()
        except SystemExit as x: e = str(x)
        finally: sys.argv, sys.stdout = av, so_
        return b.getvalue(), e
    con_tieng = lambda: [f for g, _, F in os.walk(tam_goc) for f in F if f.endswith('.wav')]; doc_csv = lambda ra: list(csv.DictReader(open(os.path.join(ra, 'diem_doan.csv'), encoding='utf-8')))
    try:
        ra = os.path.join(tam_goc, 'ra'); o, e = goi_(ra, '--viec', 'loi'); z = np.load(os.path.join(ra, 'loi.npz')); dung('viec loi', e is None and len(z['k']) == 360 and z['co_loi'].all() and z['chu'][0, 5] == 2 and z['e'].shape == (360, 24), e or '')
        o, e = goi_(ra, '--viec', 'tieng', '--chi_thu', '--thu', '200'); H = doc_csv(ra); dung('cham thu 200 doan: 150 V2 + 50 moi, in toc do roi dung', e is None and len(H) == 200 and sum(h['k'] in set(moi) for h in H) == 50 and 'THU 200 doan' in o and 'chi cham thu' in o, e or [l for l in o.splitlines() if l.startswith('THU')][0][:150])
        dung('  chi tai dung 200 tep, khong con tep tieng', sum(tai.values()) == 200 and not con_tieng()); o, e = goi_(ra, '--viec', 'tieng'); H = doc_csv(ra); ok = {h['k'] for h in H if h['trang_thai'] == 'ok'}; dung('chay tiep: du 360 doan, 1 doan hong duoc ghi ten, khong tai lai doan da cham', e is None and ok == set(tep) - {hong_} and max(n for k, n in tai.items() if k != hong_) == 1 and hong_ in json.load(open(os.path.join(ra, 'phien_tieng.json')))['doan_hong'], e or o.splitlines()[-1])
        z, y = np.load(os.path.join(ra, 'nhung_moi.npz')), np.load(os.path.join(ra, 'nhung_kiem.npz')); dung('WavLM du doan moi, 200 doan kiem lo 1 la doan V2', set(z['k'].tolist()) == set(moi) - {hong_} and set(y['k'].tolist()) <= set(V2) and len(y['k']) >= 199 and z['e'].shape[1] == 12); dung('UTMOS cham tung doan mot, diem khong trong', len(goi) >= 359 and all(h['mos'] and h['do'] and h['tc11'] for h in H if h['trang_thai'] == 'ok')); dung('khong con tep tieng trong thu muc tam', not con_tieng())
        dung('Output khong co tieng, khong co token', not [f for f in os.listdir(ra) if f.endswith(('.wav', '.onnx', '.pt'))] and not any(b'gia_token' in open(os.path.join(ra, f), 'rb').read() for f in os.listdir(ra)) and 'gia_token' not in o)
        tong = sum(map(len, tep.values())); tai.clear(); ra2 = os.path.join(tam_goc, 'ra2'); bg = M.__init__; M.__init__ = lambda s, t, tran, da: bg(s, t, .5 * tong, da); o, e = goi_(ra2, '--viec', 'tieng', '--thu', '100'); M.__init__ = bg; p = json.load(open(os.path.join(ra2, 'phien_tieng.json'))); dung('cham tran thi dung, da luu diem, khong vuot', e is None and 'CHAM TRAN' in p['ly_do_dung'] and p['da_tai_GB'] * 1e9 <= .5 * tong and len(doc_csv(ra2)) == sum(tai.values()) and not con_tieng(), e or '%s, %d doan' % (p['ly_do_dung'], sum(tai.values())))
        ra3 = os.path.join(tam_goc, 'ra3'); o, e = goi_(ra3, '--viec', 'tieng', '--vao', ra2, '--gio_toi_da', '0'); dung('phien moi doc Output cu qua --vao; het gio thi dung va luu', e is None and 'HET GIO' in o and len(doc_csv(ra3)) > len(doc_csv(ra2)), e or '')
        MAIN[0] = 'f' * 40; o, e = goi_(ra3, '--viec', 'loi'); dung('MLAAD doi ban: in canh bao, van tai ban ghim', e is None and 'CANH BAO: MLAAD DA DOI BAN' in o, e or ''); TD.SO_V2 += 1; o, e = goi_(os.path.join(tam_goc, 'ra4'), '--viec', 'tieng'); dung('so doan lech so V2: dung truoc khi tai', e and 'danh sach doan khac V2' in e); o, e = goi_(ra3, '--viec', 'loi', tam=os.path.join(ra3, 'tam')); dung('thu muc tam nam trong Output: tu choi', e and 'Output' in e)
    finally:
        for k, x in cu.items(): setattr(TD, k, x)
        for n, x in giu.items(): sys.modules.pop(n, None) if x is None else sys.modules.__setitem__(n, x)
        os.environ.pop('HF_TOKEN', None)


if __name__ == '__main__':
    print('may hoc:', MAY.ten, '| python', sys.version.split()[0], '| numpy', np.__version__); chon = [x for x in sys.argv[1:] if x.isdigit()] or list('1234567')
    for i in chon: t0 = time.time(); print('Nhom', i); globals()['t' + i](); print('  %.1f giay' % (time.time() - t0), flush=True)
    print('KET QUA:', 'DAT HET' if not HONG else 'HONG %d: %s' % (len(HONG), HONG)); sys.exit(1 if HONG else 0)
