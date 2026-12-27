"""trich_diem.py - phien tieng tren Kaggle RIENG TU (muc 14, 18, 19 cua ke hoach). Nguoi dung da cho tai: 05_khoa_VO.md, 26/12/2026 19:16.

--viec loi : doc meta.csv (chi chu) cua cac cong cu, tinh nhung MiniLM -> loi.npz. Du de chay phep 2 va muc 11.
--viec tieng: tai tung lo doan tieng vao --tam, cham UTMOS + may do + 12 dac trung + WavLM (doan moi) -> diem_doan.csv, nhung_moi.npz, nhung_kiem.npz
              200 doan dau la phan cham thu: in toc do, du bao; hong qua 10% thi dung. --chi_thu: dung sau phan thu.
Chi SO duoc ghi vao --ra. Tep tieng nam o --tam (/kaggle/temp), xoa ngay sau khi cham. Tong tai (ca mo hinh) vuot --tran_gb thi dung.
Token: bien moi truong HF_TOKEN, chi gui toi https://huggingface.co, khong in ra. Khong can tieng.npz: danh sach doan V2 tai tao bang seed 0.
Dut phien: gan Output cua phien truoc vao --vao, chay lai cung lenh thi lam tiep.
"""
import argparse, csv, hashlib, io, json, os, re, shutil, sys, tempfile, threading, time, urllib.parse as q, urllib.request as u
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HF = 'https://huggingface.co/'; DS = 'datasets/mueller91/MLAAD'; GHIM = 'd7a7baa1'      # muc 4
DATA = 'datasets/mueller91/human-perception-audio-deepfake-2026/resolve/5b8c87d214b883ccd6df98e7516bcae6d5b2e539/data.csv'
SHA_DATA = 'e814ebab83baf731c53e3f91a05edaa496cefab388ba760dcf8a7ac3104247de'
MOS_KHO, MOS_TEN, MOS_TEP = 'tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', 'utmos22_strong_step7459_v1.pt'
DO_KHO, DO_SHA, DO_TEP = 'SpeechAntiSpoofingBenchmarks/W2V2-AASIST', 'c35ebb46ef941067989ae751d956479e640f6459', 'w2v2-aasist.onnx'
WAVLM, MINILM = 'microsoft/wavlm-base', 'sentence-transformers/all-MiniLM-L6-v2'
GB_V2, DAI_DO, LO, SO_DOAN, SO_V2 = 4.8e9, 64600, 96, 15420, 12416
ch = lambda x: re.sub('[^a-z0-9]', '', x.lower())
la_hf = lambda url: (lambda p: p.scheme == 'https' and p.hostname == 'huggingface.co')(q.urlparse(url))


# ------------------------------------------------------------------ mang
class ChuyenHuong(u.HTTPRedirectHandler):
    """Sang may chu khac huggingface.co (hoac roi https) thi bo token."""
    def redirect_request(s, r, f, c, m, h, n):
        z = super().redirect_request(r, f, c, m, h, n)
        if z is not None and not la_hf(z.full_url): z.remove_header('Authorization')
        return z


class Mang:
    def __init__(s, token, tran=7.8e9, da_tai=0): s._t = token; s.op = u.build_opener(ChuyenHuong); s.hong = []; s.tran, s.tong, s.khoa = tran, da_tai, threading.Lock()

    def cong(s, n):
        with s.khoa: s.tong += n

    def du(s, n): return s.tong + n <= s.tran

    def yeu_cau(s, url): return u.Request(url, headers={'Authorization': 'Bearer ' + s._t} if s._t and la_hf(url) else {})

    def mo(s, url, lan=6):
        er = ''
        for i in range(lan):
            try:
                with s.op.open(s.yeu_cau(url), timeout=60) as f: b = f.read(); s.cong(len(b)); return b, f.headers
            except Exception as e:
                er = '%s %s' % (type(e).__name__, getattr(e, 'code', '')); ma = getattr(e, 'code', None)
                if ma in (401, 403, 404): break
                time.sleep(3 * 2 ** i if ma == 429 else 1 + i)
        s.hong.append((url[len(HF):][-160:], er)); return None, None

    def js(s, url): b, h = s.mo(url); return (json.loads(b), h) if b is not None else (None, None)


def ghim(m):
    """Doi GHIM thanh ma 40 ky tu; ghi lai nhanh main hien tai (muc 4: main da doi thi khai ro)."""
    d, _ = m.js(HF + 'api/' + DS)
    if not d: sys.exit('DUNG: khong mo duoc MLAAD. Kiem HF_TOKEN va nut dong y dieu kien.')
    if not d['sha'].startswith(GHIM): print('!!! CANH BAO: MLAAD DA DOI BAN: main = %s, sua %s; ban ghim %s. vo2.py tai nhanh main, nen khong chac V2 dung ban nao (muc 4).' % (d['sha'][:12], d.get('lastModified'), GHIM), flush=True)
    if d['sha'].startswith(GHIM): return d['sha'], d['sha']
    for t in range(20):
        c, _ = m.js(HF + 'api/' + DS + '/commits/main?p=%d' % t)
        for x in c or []:
            if x['id'].startswith(GHIM): return x['id'], d['sha']
        if not c: break
    sys.exit('DUNG: khong thay ban ghim %s trong lich su; main dang la %s' % (GHIM, d['sha'][:12]))


def cay(m, sh, d):
    o = {}; U = HF + 'api/' + DS + '/tree/' + sh + '/' + q.quote(d) + '?limit=1000'
    while U:
        if not la_hf(U): raise RuntimeError('trang ke tiep khong o huggingface.co')
        x, h = m.js(U)
        if x is None: raise RuntimeError('khong liet ke duoc ' + d)
        o.update({z['path']: z.get('size', 0) for z in x if z.get('type', 'file') == 'file'}); g = re.search(r'<([^>]+)>; rel="next"', h.get('Link') or ''); U = g and g.group(1)
    return o


def doc_meta(b):
    """Giong ham meta cua vo2.py (cung cach chon cot), them do dai. Tra ve {ten tep: (loi, do dai)}."""
    t = b.decode('utf8', 'replace'); o = {}
    for r in csv.DictReader(io.StringIO(t), delimiter='|' if t[:300].count('|') > 2 else ','):
        f = next((v for k, v in r.items() if k and 'path' in k and 'orig' not in k and v), None); x = next((v for k, v in r.items() if k and 'transcript' in k), '')
        try: L = float(next((v for k, v in r.items() if k and 'duration' in k), 'nan'))
        except (TypeError, ValueError): L = float('nan')
        if f: o[os.path.basename(f)] = (x or '', L)
    return o


def so_chu(x):
    """len ky tu, so dau cau (y vo2.py) | loi manh: so tu, do dai tu tb, so chu so, so ten rieng (tu viet hoa khong dung dau cau, bo I)."""
    tu = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*", x); rieng = 0
    for m in re.finditer(r"[A-Z][A-Za-z'’]*", x):
        truoc = x[:m.start()].rstrip(' "“‘\'('); rieng += bool(truoc) and bool(truoc[-1] not in '.!?:' or re.search(r'\b(Mr|Mrs|Ms|Dr|St)\.$', truoc)) and not re.match(r"I(['’]|$)", m.group()) and not (m.start() and x[m.start() - 1].isalnum())
    return [len(x), sum(c in ',.;:?!"' for c in x), len(tu), float(np.mean([len(t) for t in tu])) if tu else 0., sum(c.isdigit() for c in x), rieng]


# ------------------------------------------------------------------ 12 dac trung cua N7, chi numpy (muc 7)
TEN_TC = ['F0 trung vi (nua cung so voi 55 Hz)', 'F0 do lech (nua cung)', 'ti le huu thanh', 'do lech nang luong dB', 'ti le lang', 'quang lang moi giay', 'trong tam pho tb', 'trong tam pho do lech', 'cat pho 95% tb', 'do phang pho tb', 'ti le nang luong tren 4 kHz', 'tan so goc']


def dac_trung(x, goc, sr=16000):
    w, b = 640, 160; x = np.asarray(x, float); x = x if len(x) >= w else np.pad(x, (0, w - len(x)))
    K = np.lib.stride_tricks.sliding_window_view(x, w)[::b]; db = 20 * np.log10(np.sqrt((K ** 2).mean(1)) + 1e-8); noi = db > max(db.max() - 40, -70)
    Z = (K - K.mean(1, keepdims=True)) * np.hanning(w); S = np.abs(np.fft.rfft(Z, 2 * w)) ** 2; ac = np.fft.irfft(S)[:, :w]; wac = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(w), 2 * w)) ** 2)[:w]
    a, z = sr // 400, sr // 65; r = ac[:, a:z] / wac[a:z] / (ac[:, :1] / wac[0] + 1e-12); dinh = r.max(1); huu = noi & (dinh > .5)
    lag = a + np.argmax(r >= .9 * dinh[:, None], 1).astype(int)                       # dinh dau tien gan cao nhat: tranh nham xuong quang tam
    for i in np.where(huu)[0]:
        while lag[i] + 1 < z and r[i, lag[i] + 1 - a] > r[i, lag[i] - a]: lag[i] += 1
    f0 = 12 * np.log2(sr / lag[huu] / 55) if huu.any() else np.array([np.nan]); fr = np.fft.rfftfreq(2 * w, 1 / sr); P = S[noi] + 1e-12 if noi.any() else S + 1e-12; T = P.sum(1)
    tt = P @ fr / T; cat = fr[(np.cumsum(P, 1) >= .95 * T[:, None]).argmax(1)]; lang = ~noi; vao = int((lang[1:] & ~lang[:-1]).sum() + lang[0])
    return [float(np.median(f0)), float(f0.std()), float(huu.sum() / max(noi.sum(), 1)), float(db[noi].std()) if noi.any() else 0., float(lang.mean()), vao / (len(x) / sr), float(tt.mean()), float(tt.std()),
            float(cat.mean()), float(np.exp(np.log(P).mean(1) - np.log(P.mean(1))).mean()), float(P[:, fr > 4000].sum() / P.sum()), float(goc)]


def diem_do(ra):
    """Lay mot so tu dau ra ONNX: cao = giong nguoi that hon. 1 gia tri: dung nguyen; 2 gia tri: lop 1 (that) tru lop 0 (gia)."""
    H = [np.asarray(o, float).reshape(-1) for o in ra]; g = [h for h in H if h.size in (1, 2)]
    if len(g) != 1: raise ValueError('dau ra ONNX khong ro rang: %s' % [np.shape(o) for o in ra])
    return float(g[0][0] if g[0].size == 1 else g[0][1] - g[0][0])


def lap(x, n=DAI_DO):
    if not len(x): raise ValueError('tep rong')
    return np.resize(np.asarray(x, np.float32), n)                                   # dai thi cat dau, ngan thi lap lai


# ------------------------------------------------------------------ chon doan giong het vo2.py
def cat_v2(K, S):
    """Dong 38 cua vo2.py: xep ten, hoan vi seed 0, lay den khi tong dung luong cham 4,8 GB. Tra ve (doan V2, doan chua dung)."""
    P = sorted(k for k in K if k in S); P = [P[i] for i in np.random.default_rng(0).permutation(len(P))]; n = int((np.cumsum([S[p] for p in P]) < GB_V2).sum()); return P[:n], P[n:]


def chon(m, sh, a):
    f = tim(a, 'data.csv'); b = open(f, 'rb').read() if f else m.mo(HF + DATA)[0]
    if b is None or hashlib.sha256(b).hexdigest() != SHA_DATA: sys.exit('DUNG: data.csv khong tai duoc hoac khac ban ghim')
    R = list(csv.DictReader(io.StringIO(b.decode('utf-8'), newline=''))); x, _ = m.js(HF + 'api/' + DS + '/tree/' + sh + '/fake/en?limit=1000'); M = {ch(d['path'].split('/')[-1]): d['path'] for d in x}
    K = {M[ch(r['attack_id'])] + '/' + r['filename'] for r in R if r['true_label'] == 'fake' and not r['attack_id'].startswith(('ASVSpoof5', 'dev01')) and ch(r['attack_id']) in M}; D = sorted({k.rsplit('/', 1)[0] for k in K})
    with ThreadPoolExecutor(8) as ex: S = {k: v for o in ex.map(lambda d: cay(m, sh, d), D) for k, v in o.items()}
    V2, moi = cat_v2(K, S); khop = (len(V2) + len(moi), len(V2)) == (SO_DOAN, SO_V2)
    print('doan tren kho %d (V2 ghi %d) | phan V2 %d (V2 ghi %d) | chua dung %d | GB %.2f + %.2f | %s' % (len(V2) + len(moi), SO_DOAN, len(V2), SO_V2, len(moi), sum(S[p] for p in V2) / 1e9, sum(S[p] for p in moi) / 1e9, 'KHOP' if khop else 'KHONG KHOP'), flush=True)
    t = tim(a, 'tieng.npz')
    if t:
        la = {str(k) for k in np.load(t)['k']} - set(V2); print('doi chieu tieng.npz cua V2: %d doan khong nam trong danh sach tai tao' % len(la), flush=True); khop = khop and not la
    if not khop and not a.chap_nhan_lech: sys.exit('DUNG truoc khi tai tieng: danh sach doan khac V2, chia "V2 / chua dung" se sai. Bao dieu phoi.')
    return V2, moi, D, sorted(K - set(S)), S


def tim(a, f): return next((os.path.join(v, f) for v in a.vao if os.path.exists(os.path.join(v, f))), None)


def ghi_js(p, o): json.dump(o, open(p + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)


def nang(d): return sum(os.path.getsize(os.path.join(g, f)) for g, _, F in os.walk(d) for f in F if not os.path.islink(os.path.join(g, f)))


def dem_tai(m, d, ham):
    """Thu vien khac tu tai vao thu muc d: cong phan tang them vao tong."""
    t = nang(d); o = ham(); m.cong(max(nang(d) - t, 0)); return o


def viec_loi(m, sh, main_, a):
    V2, moi, D, thieu, _ = chon(m, sh, a); k = V2 + moi
    with ThreadPoolExecutor(8) as ex: B = list(ex.map(lambda d: m.mo(HF + DS + '/resolve/' + sh + '/' + q.quote(d) + '/meta.csv')[0], D))
    TX = {d + '/' + f: v for d, b in zip(D, B) if b for f, v in doc_meta(b).items()}; X = [TX.get(p, ('', np.nan))[0] for p in k]
    import torch; from transformers import AutoModel, AutoTokenizer                  # MiniLM nhu vo2.py: lo 128, toi da 96 tu, trung binh theo mat na
    tk, M = dem_tai(m, a.tam, lambda: (AutoTokenizer.from_pretrained(MINILM), AutoModel.from_pretrained(MINILM).eval())); H = []
    with torch.inference_mode():
        for i in range(0, len(X), 128): b = tk(X[i:i + 128], padding=True, truncation=True, max_length=96, return_tensors='pt'); h = M(**b).last_hidden_state; w = b.attention_mask[..., None]; H.append(((h * w).sum(1) / w.sum(1)).numpy())
    co = np.array([p in TX for p in k]); np.savez_compressed(os.path.join(a.ra, 'loi.npz'), k=np.array(k), e=np.concatenate(H), chu=np.array([so_chu(x) for x in X], float), co_loi=co, L_meta=np.array([TX.get(p, ('', np.nan))[1] for p in k]))
    ghi_js(os.path.join(a.ra, 'phien_loi.json'), dict(mlaad=sh, main=main_, main_con_la_ban_ghim=sh == main_, minilm=getattr(M.config, '_commit_hash', None), doan_V2=len(V2), doan_moi=len(moi), doan_khong_thay_tren_kho=thieu, meta_hong=[d for d, b in zip(D, B) if not b], co_loi=int(co.sum()), tep_hong=m.hong, da_tai_GB=m.tong / 1e9))
    print('XONG loi | co loi', int(co.sum()), '/', len(k), '| da tai GB %.2f' % (m.tong / 1e9))


COT = ['k', 'trang_thai', 'L', 'sr', 'mos', 'do'] + ['tc%d' % i for i in range(12)]


def thu_tu(V2, moi, xong, thu):
    """Phan thu (3/4 doan V2, 1/4 doan moi), roi het doan V2, sau cung doan moi. Trong moi loai giu thu tu hoan vi seed 0, nen dung giua chung van la mau ngau nhien."""
    A, B = [k for k in V2 if k not in xong], [k for k in moi if k not in xong]; a = thu * 3 // 4; return A[:a] + B[:thu - a] + A[a:] + B[thu - a:]


def viec_tieng(m, sh, main_, a):
    try: import onnxruntime as ort
    except ImportError: sys.exit('DUNG truoc khi tai: may nay chua co onnxruntime (can cho may do). Khong tu cai; can cho phep, xem CHO_CAI_ONNXRUNTIME trong so.')
    import soundfile as sf, torch, torchaudio; from transformers import AutoModel
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.set_num_threads(os.cpu_count()); torch.manual_seed(0); ra = a.ra; t0 = time.time(); V2, moi, D, thieu, S = chon(m, sh, a)
    f_d, f_e, f_c, f_p = (os.path.join(ra, f) for f in ('diem_doan.csv', 'nhung_moi.npz', 'nhung_kiem.npz', 'phien_tieng.json'))
    xong = {r['k'] for r in csv.DictReader(open(f_d, encoding='utf-8')) if r['trang_thai'] == 'ok'} if os.path.exists(f_d) else set()   # doan hong duoc thu lai
    nap_npz = lambda f: {str(k): (e, L, s) for z in [np.load(f)] for k, e, L, s in zip(z['k'], z['e'], z['L'], z['s'])} if os.path.exists(f) else {}
    EM, EK = nap_npz(f_e), nap_npz(f_c); ms = set(moi); xong -= ms - set(EM); can = thu_tu(V2, moi, xong, a.thu); kiem = {V2[i] for i in np.random.default_rng(0).choice(len(V2), min(200, len(V2)), replace=False)}
    ptep = os.path.join(a.tam, DO_TEP); url = HF + DO_KHO + '/resolve/' + DO_SHA + '/' + DO_TEP
    ong = sum(S[k] for k in can) / 1e9; print('con cham %d doan, tieng %.2f GB; da tai %.2f GB; mo hinh con lai uoc 2,05 GB (may do 1,26; UTMOS 0,41; WavLM 0,38); tran %.2f GB' % (len(can), ong, m.tong / 1e9, m.tran / 1e9), flush=True)
    if m.tong / 1e9 + ong + 2.05 > m.tran / 1e9: print('!!! CANH BAO: uoc vuot tran, se dung truoc khi het doan MOI (doan V2 cham truoc). Muon du thi xin nang --tran_gb.', flush=True)
    if not os.path.exists(ptep):
        if not m.du(1.27e9): sys.exit('DUNG: tai may do se vuot tran')
        b, _ = m.mo(url)
        if b is None: sys.exit('DUNG: khong tai duoc may do: %s' % m.hong[-1:])
        open(ptep + '.tmp', 'wb').write(b); os.replace(ptep + '.tmp', ptep); del b
    h = hashlib.sha256()
    with open(ptep, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    try: ss = ort.InferenceSession(ptep, providers=[p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()])
    except Exception as e: sys.exit('DUNG: khong nap duoc %s: %s' % (DO_TEP, repr(e)[:300]))
    vao = ss.get_inputs()[0]; may_do = lambda x: diem_do(ss.run(None, {vao.name: lap(x).reshape([1] * (len(vao.shape) - 1) + [DAI_DO])}))
    if not m.du(max(.8e9 - nang(os.path.join(a.tam, 'hf')) - nang(os.path.join(a.tam, 'torch')), 0)): sys.exit('DUNG: tai UTMOS va WavLM se vuot tran')
    mos = dem_tai(m, a.tam, lambda: torch.hub.load(MOS_KHO, MOS_TEN, trust_repo=True, skip_validation=True)).to(dev).eval(); wl = dem_tai(m, a.tam, lambda: AutoModel.from_pretrained(WAVLM)).to(dev).eval()
    w_mos = [os.path.join(g, f) for g, _, F in os.walk(a.tam) for f in F if f == MOS_TEP]
    ghi = dict(mlaad=sh, main=main_, main_con_la_ban_ghim=sh == main_, may_do=dict(kho=DO_KHO, sha=DO_SHA, tep=DO_TEP, sha256=h.hexdigest(), vao=str(vao.shape), ra=[str(o.shape) for o in ss.get_outputs()], chay_tren=ss.get_providers()), mos=dict(kho=MOS_KHO, tep=MOS_TEP, sha256=hashlib.sha256(open(w_mos[0], 'rb').read()).hexdigest() if w_mos else 'KHONG THAY TEP'),
               wavlm=getattr(wl.config, '_commit_hash', None), phien_ban=dict(python=sys.version.split()[0], torch=torch.__version__, torchaudio=torchaudio.__version__, onnxruntime=ort.__version__, numpy=np.__version__, soundfile=sf.__version__), thiet_bi=dev, cpu=os.cpu_count(), chieu_diem='CHUA KIEM: can --that')
    print('may', dev, '| may do chay tren', ss.get_providers(), 'vao', vao.shape, 'ra', ghi['may_do']['ra'], '| nap xong', round(time.time() - t0), 'giay', flush=True)

    def nap(p):                                                                      # y ham doc cua vo2.py: 8 giay dau, 16 kHz
        x, s = sf.read(p, dtype='float32', always_2d=True); x = torch.tensor(x.mean(1)); L = len(x) / s; x = torchaudio.functional.resample(x[:s * 8], s, 16000) if s != 16000 else x[:128000]; return L, s, x

    def wav(b):                                                                      # y vong WavLM cua vo2.py, dinh 0,7; b = [(k, x, L, s)]
        X = [z[1] / (z[1].abs().max() + 1e-6) * .7 for z in b]; X = [x if len(x) >= 8000 else torch.nn.functional.pad(x, (0, 8000 - len(x))) for x in X]; n = max(map(len, X))
        H = torch.stack(wl(torch.stack([torch.nn.functional.pad(x, (0, n - len(x))) for x in X]).to(dev), output_hidden_states=True).hidden_states[1:]).mean(0).float(); o = {}
        for z, x, g in zip(b, X, H): g = g[:max(1, int(len(x) / n * len(g)))]; o[z[0]] = (torch.cat([g.mean(0), g.std(0, unbiased=False)]).cpu().numpy(), z[2], z[3])
        return o

    if a.that:                                                                       # vai doan giong THAT do nguoi dung cung cap; khong tu tai
        ghi['diem_giong_that'] = [may_do(nap(os.path.join(a.that, f))[2].numpy()) for f in sorted(os.listdir(a.that)) if f.lower().endswith(('.wav', '.flac'))]
    H, dg, dem, ly_do = [], {}, 0, 'het doan'; t1 = time.time(); tl = tempfile.mkdtemp(prefix='tieng_', dir=a.tam)

    def tai(k):
        b, _ = m.mo(HF + DS + '/resolve/' + sh + '/' + q.quote(k))
        if b is None: return k, None
        p = os.path.join(tl, hashlib.sha1(k.encode()).hexdigest() + '.wav'); open(p, 'wb').write(b); return k, p

    def luu():
        with open(f_d, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, COT)
            if f.tell() == 0: w.writeheader()
            w.writerows(H)
        H.clear()
        for f, E in ((f_e, EM), (f_c, EK)):
            if E: np.savez(f + '.tmp.npz', k=np.array(list(E)), e=np.stack([v[0] for v in E.values()]), L=[v[1] for v in E.values()], s=[v[2] for v in E.values()]); os.replace(f + '.tmp.npz', f)
        ghi.update(giay=time.time() - t0, doan_phien_nay=dem, con_lai=len(can) - dem, giay_tung_viec=dg, da_tai_GB=m.tong / 1e9, tep_hong_mang=m.hong, doan_khong_thay_tren_kho=thieu); ghi_js(f_p, ghi)

    def bam(ten, ham): t = time.time(); o = ham(); dg[ten] = dg.get(ten, 0) + time.time() - t; return o

    thu = min(a.thu, len(can)); moc = list(range(0, thu, 50)) + list(range(thu, len(can), LO)) + [len(can)]; lo = [can[i:j] for i, j in zip(moc, moc[1:])]
    with ThreadPoolExecutor(16) as ex, torch.inference_mode():
        gui = lambda b: [ex.submit(tai, k) for k in b] if m.du(sum(S[k] for k in b)) else None; sau = gui(lo[0]) if lo else None
        for i, b in enumerate(lo):
            nay = sau if sau is not None else gui(b)
            if nay is None: ly_do = 'CHAM TRAN %.2f GB' % (m.tran / 1e9); break
            cho = sum(S[k] for k in b); la_thu = dem < thu; tiep = lo[i + 1] if i + 1 < len(lo) else []
            sau = [ex.submit(tai, k) for k in tiep] if tiep and not la_thu and m.du(cho + sum(S[k] for k in tiep)) else None      # tai truoc lo sau trong luc cham
            wv = []
            for z in nay:
                k, p = bam('cho_mang', z.result); r = dict(k=k, trang_thai='khong tai duoc'); dem += 1
                if p:
                    try:
                        L, s, x = nap(p); r.update(trang_thai='ok', L=L, sr=s); v = x.numpy()
                        for ten, ham in (('mos', lambda: float(mos(x[None].to(dev), sr=16000).reshape(-1)[0])), ('do', lambda: may_do(v)), ('tc', lambda: dac_trung(v, s))):   # tung doan mot, khong dem so 0
                            try: o = bam(ten, ham); r.update({'tc%d' % j: y for j, y in enumerate(o)} if ten == 'tc' else {ten: o})
                            except Exception as e: r['trang_thai'] = 'loi %s: %s' % (ten, repr(e)[:80])
                        if k in ms: wv.append((k, x, L, s))
                        elif k in kiem and k not in EK: EK.update(bam('wavlm', lambda: wav([(k, x, L, s)])))      # lo 1, de so voi tieng.npz (muc 17, loi 16)
                    except Exception as e: r['trang_thai'] = 'hong: ' + repr(e)[:80]
                    finally: os.remove(p)                                            # xoa tung tep vua tai, khong giu tieng
                H.append(r)
            wv.sort(key=lambda z: len(z[1]))
            for j in range(0, len(wv), 12): EM.update(bam('wavlm', lambda: wav(wv[j:j + 12])))
            giay = (time.time() - t1) / dem; het_gio = (time.time() - t0) / 3600 > a.gio_toi_da
            if dem == thu:
                hong = [r['trang_thai'] for r in H if r['trang_thai'] != 'ok']; print('THU %d doan: %.2f giay/doan | tung viec %s | hong %d | UOC con %.1f gio, ca phien %.1f GB' % (dem, giay, {k: round(v / dem, 2) for k, v in dg.items()}, len(hong), giay * (len(can) - dem) / 3600, (m.tong + sum(S[k] for k in can[dem:])) / 1e9), flush=True)
                luu()
                if len(hong) > .1 * dem: ly_do = 'PHAN THU HONG QUA 10%%: %s' % hong[:3]; break
                if a.chi_thu: ly_do = 'chi cham thu'; break
            if len(H) >= 500 - LO or i + 1 == len(lo) or het_gio: luu(); print('doan %d/%d | %.2f giay/doan | da tai %.2f GB | con khoang %.1f gio' % (dem, len(can), giay, m.tong / 1e9, giay * (len(can) - dem) / 3600), flush=True)
            if het_gio and i + 1 < len(lo): ly_do = 'HET GIO %.1f' % a.gio_toi_da; break
        for z in sau or []:                                                          # lo tai truoc nhung khong dung: xoa
            k, p = z.result(); p and os.path.exists(p) and os.remove(p)
    if H: luu()
    cuoi = {r['k']: r for r in csv.DictReader(open(f_d, encoding='utf-8'))} if os.path.exists(f_d) else {}
    if ghi.get('diem_giong_that'):
        g = [float(r['do']) for r in cuoi.values() if r['do']]; ghi['chieu_diem'] = 'dung: that cao hon gia' if np.median(ghi['diem_giong_that']) > np.median(g) else 'NGUOC hoac khong ro: KHONG lat theo nhan nguoi nghe, bao dieu phoi'
    ok = {k for k, r in cuoi.items() if r['trang_thai'] == 'ok'}; ghi.update(ly_do_dung=ly_do, doan_hong={k: r['trang_thai'] for k, r in cuoi.items() if k not in ok}, V2_da_cham=len(ok & set(V2)), moi_da_cham=len(ok & ms), da_tai_GB=m.tong / 1e9); ghi_js(f_p, ghi)
    try: os.rmdir(tl)
    except OSError: print('con sot tep trong', tl)
    print('XONG trich_diem | dung vi:', ly_do, '| V2 %d/%d | moi %d/%d | hong %d | da tai %.2f GB' % (len(ok & set(V2)), len(V2), len(ok & ms), len(moi), len(ghi['doan_hong']), m.tong / 1e9), flush=True)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--viec', choices=['loi', 'tieng'], required=True); a.add_argument('--vao', nargs='*', default=[]); a.add_argument('--ra', required=True); a.add_argument('--tam', default='/kaggle/temp/vo_tam')
    a.add_argument('--thu', type=int, default=200); a.add_argument('--chi_thu', action='store_true'); a.add_argument('--tran_gb', type=float, default=7.8); a.add_argument('--gio_toi_da', type=float, default=11.)
    a.add_argument('--chap_nhan_lech', action='store_true'); a.add_argument('--that', help='thu muc vai doan giong that de kiem chieu diem may do'); a = a.parse_args()
    tam, ra = os.path.realpath(a.tam), os.path.realpath(a.ra); trong = lambda x, y: os.path.commonpath([x, y]) == y
    if trong(tam, os.path.realpath('/kaggle/working')) or trong(tam, ra): sys.exit('DUNG: thu muc tam khong duoc nam trong Output')
    tk = os.environ.pop('HF_TOKEN', '').strip(); [os.environ.pop(k, None) for k in ('HUGGING_FACE_HUB_TOKEN', 'HUGGINGFACE_HUB_TOKEN')]   # thu vien khac va ma torch.hub khong thay token
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HOME=os.path.join(tam, 'hf'), TORCH_HOME=os.path.join(tam, 'torch'), DISABLE_SAFETENSORS_CONVERSION='1')
    if not tk: sys.exit('DUNG: chua dat bien moi truong HF_TOKEN')
    os.makedirs(ra, exist_ok=True); os.makedirs(tam, exist_ok=True)
    for f in ('diem_doan.csv', 'nhung_moi.npz', 'nhung_kiem.npz', 'phien_tieng.json', 'phien_loi.json', 'loi.npz'):                      # lam tiep phien truoc
        if not os.path.exists(os.path.join(ra, f)) and tim(a, f): shutil.copyfile(tim(a, f), os.path.join(ra, f))
    da = max([json.load(open(os.path.join(ra, f), encoding='utf-8')).get('da_tai_GB', 0) for f in ('phien_loi.json', 'phien_tieng.json') if os.path.exists(os.path.join(ra, f))] + [0])     # tong tai cong don qua cac lan chay
    m = Mang(tk, a.tran_gb * 1e9, da * 1e9); sh, main_ = ghim(m); print('MLAAD', sh, '| main con la ban ghim:', sh == main_, '| da tai truoc do %.2f GB' % da, flush=True); (viec_loi if a.viec == 'loi' else viec_tieng)(m, sh, main_, a)


if __name__ == '__main__': main()
