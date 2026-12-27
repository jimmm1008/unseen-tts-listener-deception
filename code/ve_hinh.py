"""ve_hinh.py - ve Hinh 2, 3, 4 (muc 20) tu tep ket qua cua phan_tich.py. Chi can numpy va Pillow.
Chay: python ve_hinh.py --kq ket_qua/lan1 --ra ket_qua/lan1/hinh [--rq2_cung data.csv vo_ho.csv]
Khong tinh lai hay chon ket qua: Hinh 2 ve MOI dong co khoang trong bang_4. Thieu tep nao thi bao va bo qua hinh do.
"""
import argparse, csv, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

XANH, MUC, PHU, LUOI, NEN = '#257de0', '#191919', '#666666', '#e7e7e7', '#ffffff'
PHONG = [('C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/arialbd.ttf'), ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'), ('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf')]
CHU = next((p for p in PHONG if os.path.exists(p[0])), None)
ph = lambda co, dam=False: ImageFont.truetype(CHU[dam], co) if CHU else ImageFont.load_default(co)
so = lambda x: float(x) if x not in ('', None, 'None') else np.nan


class Khung:
    """Mot o ve co hai truc; toa do diem anh, 300 dpi."""
    def __init__(s, d, x0, y0, x1, y1, xl, yl): s.d, s.b, s.xl, s.yl = d, (x0, y0, x1, y1), xl, yl
    X = lambda s, v: s.b[0] + (v - s.xl[0]) / (s.xl[1] - s.xl[0]) * (s.b[2] - s.b[0])
    Y = lambda s, v: s.b[3] - (v - s.yl[0]) / (s.yl[1] - s.yl[0]) * (s.b[3] - s.b[1])

    def truc(s, xt, yt, xf, yf, xn, yn):
        x0, y0, x1, y1 = s.b
        for v in xt: s.d.line([s.X(v), y0, s.X(v), y1], fill=LUOI, width=2); s.d.text((s.X(v), y1 + 14), xf(v), fill=PHU, font=ph(30), anchor='ma')
        for v in yt: s.d.line([x0, s.Y(v), x1, s.Y(v)], fill=LUOI, width=2); s.d.text((x0 - 14, s.Y(v)), yf(v), fill=PHU, font=ph(30), anchor='rm')
        s.d.line([x0, y1, x1, y1], fill=PHU, width=2); s.d.text(((x0 + x1) / 2, y1 + 62), xn, fill=MUC, font=ph(34), anchor='ma'); s.d.text((x0, y0 - 24), yn, fill=MUC, font=ph(34), anchor='ls')

    def diem(s, x, y, r=9):
        """Diem ban trong suot co vien trang de thay cho chong nhau."""
        o = Image.new('RGBA', s.d._image.size, (0, 0, 0, 0)); e = ImageDraw.Draw(o); r = np.broadcast_to(r, len(x))
        for i in np.argsort(-r): a, b, q = s.X(x[i]), s.Y(y[i]), r[i]; e.ellipse([a - q - 2, b - q - 2, a + q + 2, b + q + 2], fill=NEN); e.ellipse([a - q, b - q, a + q, b + q], fill=(37, 125, 224, 200))
        s.d._image.paste(o, (0, 0), o)


def giay(w, h): return Image.new('RGB', (w, h), NEN)
def luu(im, p): im.save(p + '.png', dpi=(300, 300)); im.save(p + '.pdf', resolution=300); print('da ve', p)
def doc(p): return list(csv.DictReader(open(p, encoding='utf-8'))) if os.path.exists(p) else None
def vach(a, b, n=6):
    b_ = (b - a) / n; m = 10 ** np.floor(np.log10(b_)); k = m * min((1, 2, 5, 10), key=lambda q: abs(q * m - b_)); return np.arange(np.ceil(a / k - 1e-9), np.floor(b / k + 1e-9) + 1) * k + 0.0


TEN = {'02_v2/M4-M2': 'Test 1: M4 − M2, unseen generators', '03_phep_2/phep_2': 'Test 2: N4 − N2, unseen families', '05_phep_3/phep_3': 'Test 3: N6 − N5, beyond MOS and detector'}

NHAN = {  # ten trong bang 4 -> nhan tieng Anh; ten la thi in nguyen de khong bo sot dong nao
    '02_v2/M4-may_do_cung': 'M4 − original detector (hard decision)', '02_v2/M4-M1': 'M4 − listener history only', '03_phep_2/D1': 'Family split, Test 1 models (M4 − M2)', '03_phep_2/H0': 'Test 2 with online history',
    '04_rq1b/S1_co_bo_cau': 'Test 2, shared sentences removed (same as Test 2)', '04_rq1b/S1_khong_bo_cau': 'Test 2, shared sentences kept', '04_rq1b/S2': 'Stronger text baseline', '04_rq1b/W1': 'Within-generator AUC, N4 − N2', '04_rq1b/W3/giua': 'Audio score averaged by generator',
    '05_phep_3/N5_tru_N2': 'MOS and detector added, no audio embedding', '05_phep_3/A5_mos': 'MOS only added', '05_phep_3/A5_do': 'Detector score only added', '05_phep_3/phep_2_tren_cung_luot': 'Test 2 on the Test 3 sample', '05_phep_3/H0_phep_3': 'Test 3 with online history', '05_phep_3/V3_mem': 'M4 − public detector (soft score)',
    '07_doan_moi/M4-M2': 'Reserved clips, M4 − M2', '07_doan_moi/N4-N2': 'Reserved clips, N4 − N2'}
NHAN.update({'09_phu_tat_ca/' + k: v for k, v in {'D2_bo_griffin_lim': 'Griffin-Lim removed', 'D2_bo_ljspeech': 'LJSpeech family removed', 'D3_bo_nguoi_trung_luot': 'Listeners with duplicate rounds removed', 'A2': 'No transcript features', 'A2/loi_dong_gop_vao_moc': 'Transcript added to baseline', 'A2/loi_dong_gop_khi_co_am': 'Transcript added when audio is present',
    'A4': 'Sampling rate added to baseline', 'A1': 'No listener history', 'G4-G2': 'Gradient boosting', 'biet_cong_cu': 'Reference only: generator rate known', 'D4_bo_luot_1': 'Round 1 removed', 'D4_bo_luot_1/chi_cat_tap_thu': 'Round 1 removed from test only', 'D4_ba_luot_dau': 'Rounds 1–3 only', 'D4_ba_luot_dau/chi_cat_tap_thu': 'Rounds 1–3 only, test only',
    'D4_tu_luot_11': 'Round 11 onward', 'D4_tu_luot_11/chi_cat_tap_thu': 'Round 11 onward, test only', 'D5_nguoi_moi_ho_moi': 'New families and new listeners', 'ho_60_p04': 'Alternative table of 60 families', 'gom_tacotron_vao_ljspeech': 'Other Tacotron merged into LJSpeech', 'N7-N2': '12 acoustic features instead of embedding', 'A3_32': 'Audio PCA with 32 dimensions', 'A3_64': 'Audio PCA with 64 dimensions'}.items()})


def hinh2(kq, ra):
    B = doc(os.path.join(kq, 'bang_4_moi_thiet_lap.csv'))
    if not B: return print('BO QUA Hinh 2: chua co bang_4')
    H = [(b['thiet_lap'], so(b['chenh']), so(b['duoi']), so(b['tren'])) for b in B if b['thong_ke'] == 'chenh']; bo = [h[0] for h in H if not np.isfinite(h[1:]).all()]; H = [h for h in H if np.isfinite(h[1:]).all()]
    if bo: print('Hinh 2: khong co khoang, phai ghi trong chu thich:', bo)
    H = [next((h for h in H if h[0] == k), None) for k in TEN] + [h for h in H if h[0] not in TEN]; H = [h for h in H if h]; hg = 46; L = 1130; cao = 150 + hg * len(H) + 170; im = giay(2200, cao); d = ImageDraw.Draw(im)
    a, z = min(min(h[2] for h in H), 0), max(max(h[3] for h in H), .03); q = (z - a) * .06; k = Khung(d, L, 120, 2140, 120 + hg * len(H), (a - q, z + q), (0, len(H)))
    k.truc(vach(a - q, z + q), [], lambda v: ('%.2f' % v).replace('-', '−'), str, 'Difference in AUC, with 95% interval', '')
    for v, t in ((0, '0'), (.02, '0.02'), (.03, '0.03')):
        x = k.X(v)
        for y in range(120, 120 + hg * len(H), 18): d.line([x, y, x, y + (18 if v == 0 else 9)], fill=PHU, width=3)
        d.text((x, 108), t, fill=PHU, font=ph(28), anchor='rs' if v == .02 else 'ls' if v == .03 else 'ms')
    for i, (t, c, l, u) in enumerate(H):
        y = 120 + hg * (i + .5); m = t in TEN; f = XANH if m else PHU; d.text((L - 20, y), TEN.get(t, NHAN.get(t, t)), fill=MUC, font=ph(30, m), anchor='rm'); d.line([k.X(l), y, k.X(u), y], fill=f, width=6); r = 11; d.ellipse([k.X(c) - r - 3, y - r - 3, k.X(c) + r + 3, y + r + 3], fill=NEN); d.ellipse([k.X(c) - r, y - r, k.X(c) + r, y + r], fill=f)
    luu(im, os.path.join(ra, 'hinh_2'))


def hinh3(kq, ra):
    p = os.path.join(kq, 'dd_ho.npz')
    if not os.path.exists(p): return print('BO QUA Hinh 3: chua co dd_ho.npz')
    z = np.load(p, allow_pickle=False); A, y, q = z['attack_id'], z['y'], 1 / (1 + np.exp(-z['m_N4'])); U, n = np.unique(A, return_counts=True); U = U[n >= 100]; n = n[n >= 100]; t = np.array([y[A == u].mean() for u in U]); du = np.array([q[A == u].mean() for u in U])
    J = os.path.join(kq, '04_rq1b.json'); v = json.load(open(J, encoding='utf-8')).get('phuong_sai_tuyen_tinh', {}).get('ti_le_phuong_sai') if os.path.exists(J) else None
    im = giay(2200 if v else 1150, 1150); d = ImageDraw.Draw(im); m = np.ceil(max(t.max(), du.max()) * 10 + .3) / 10; k = Khung(d, 130, 130, 1040, 960, (0, m), (0, m)); pt = lambda x: '%.0f%%' % (100 * x); k.truc(vach(0, m), vach(0, m), pt, pt, 'Mean predicted probability (N4)', 'Observed “real” rate'); d.line([k.X(0), k.Y(0), k.X(m), k.Y(m)], fill=PHU, width=3); d.text((k.X(m) - 90, k.Y(m) + 20), 'observed = predicted', fill=PHU, font=ph(28), anchor='ra'); k.diem(du, t, 3 + np.sqrt(n) * .4)
    if v:
        NM = dict(nguoi='Listener', ho='Family', cong_cu='Generator', cau='Sentence', doan='Clip'); w = [100 * v[x] for x in NM]; a, b = min(0, min(w)), max(max(w), 1); g = (b - a) * .18; k = Khung(d, 1420, 130, 2130, 960, (a - (g if a < 0 else 0), b + g), (0, 5)); k.truc(vach(a, b + g, 4), [], lambda x: ('%g%%' % round(x, 2)).replace('-', '−'), str, 'Share of variance (linear estimate)', '')
        for i, (x, c) in enumerate(zip(NM.values(), w)): Y = 130 + 166 * (i + .5); d.text((1400, Y), x, fill=MUC, font=ph(32), anchor='rm'); d.rectangle([min(k.X(0), k.X(c)), Y - 32, max(k.X(0), k.X(c)), Y + 32], fill=XANH); d.text((k.X(c) + (12 if c >= 0 else -12), Y), ('%.1f%%' % c).replace('-', '−'), fill=MUC, font=ph(30), anchor='lm' if c >= 0 else 'rm')
    luu(im, os.path.join(ra, 'hinh_3'))


def hinh4(kq, ra, cung=None):
    O = []
    if cung:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import phan_tich as P
        R = P.doc_luot(*cung); m = R['trong_bang'] & R['lan_dau']; U, (a, b) = P.cong_cu(R['A'][m], R['y'][m], R['may'][m]); O.append((b, a, np.array([(R['A'][m] == u).sum() for u in U]), 'Detector “real” rate (original study)', True, P.spearman(a, b)))
    B = doc(os.path.join(kq, 'hinh_4.csv')) if kq else None
    if B: x, y, n = (np.array([so(b[c]) for b in B]) for c in ('diem_may', 'nguoi_bi_lua', 'luot')); O.append((x, y, n, 'Mean detector score (public W2V2-AASIST)', False, None))
    if not O: return print('BO QUA Hinh 4: chua co hinh_4.csv')
    im = giay(1100 * len(O) + 50, 1150); d = ImageDraw.Draw(im); m = np.ceil(max(o[1].max() for o in O) * 10 + .3) / 10
    for i, (x, y, n, t, pt, rho) in enumerate(O):
        a, b = (0, x.max() * 1.08) if pt else (x.min() - np.ptp(x) * .06, x.max() + np.ptp(x) * .06); q = 130 + 1100 * i; k = Khung(d, q, 130, q + 910, 960, (a, b), (0, m)); g = lambda v: '%.0f%%' % (100 * v); k.truc(vach(a, b), vach(0, m), g if pt else (lambda v: ('%g' % round(v, 3)).replace('-', '−')), g, t, 'Listener “real” rate'); k.diem(x, y, 3 + np.sqrt(n) * .4)
    d.text((im.width - 60, 60), 'Point area grows with number of judgments', fill=PHU, font=ph(28), anchor='rs'); luu(im, os.path.join(ra, 'hinh_4'))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--kq', default=''); a.add_argument('--ra', required=True); a.add_argument('--rq2_cung', nargs=2); a = a.parse_args(); os.makedirs(a.ra, exist_ok=True)
    if a.kq: hinh2(a.kq, a.ra); hinh3(a.kq, a.ra)
    hinh4(a.kq, a.ra, a.rq2_cung)
