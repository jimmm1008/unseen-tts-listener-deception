"""P14: gop ho cung nha phat hanh (hau nghiem). Khong sua phan_tich.py hay vo_ho.csv. Chi in so tong hop."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
ma = r'''import sys, json, numpy as np, phan_tich as P
A_ = {'speecht5': 'microsoft', 'vibevoice': 'microsoft', 'edge': 'microsoft', 'voxcpm': 'openbmb', 'minicpm': 'openbmb'}
B_ = dict(A_, tortoise='xtts', chattts='openbmb', spark='spark-zip', zipvoice='spark-zip')
def moi(s):
    d = s.d2; H0 = d['H']; n0 = {h: int((H0 == h).sum()) for h in np.unique(H0)}; thieu = [h for h in B_ if h not in n0]
    print('P14 HO', json.dumps({h: n0.get(h) for h in B_}), 'thieu', thieu, flush=True); assert not thieu
    assert s.co_diem[d['seg']].all()
    def chay(ten, fh, moc, them, giu=False, ng=None):
        q = dict(d); q['H'] = np.array([fh.get(h, h) for h in H0]); RR = dict(s.R); RR['H'] = np.array([fh.get(h, h) if h else '' for h in s.R['H']]); RR['ho_ten'] = sorted(set(RR['H']) - {''})
        q['LS'] = P.lich_su(RR)['LS'][s.sach & (s.R['seg'] >= 0) & s.T['v2'][s.R['seg']]]; q['ho_ten'] = RR['ho_ten']; assert len(q['LS']) == len(d['y'])
        if giu:
            bd = {}
            for h in sorted(n0, key=n0.get): bd[fh.get(h, h)] = s.ban_do[h]     # ho lon nhat ghi sau cung
        else: bd = P.chia(np.unique(q['H']), P.CFG['nhom'], 0)
        r = s.phu(ten, q, moc, them, ng, ban_do=bd); print('P14', ten, 'so ho', len(set(q['H'])), json.dumps(r, default=float), flush=True)
    chay('P14_A', A_, 'N2', 'N4'); chay('P14_A_giu_chia', A_, 'N2', 'N4', True); chay('P14_A_phep3', A_, 'N5', 'N6', ng=.02); chay('P14_B', B_, 'N2', 'N4')
P.Lan.rq2 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/temp/vo/lan14b', '--da_kiem_log', '--viec', 'kiem', 'rq2']
P.main()
'''
compile(ma, 'p14', 'exec')
chay = "open('/kaggle/temp/vo/chay_p14.py','w').write(" + repr(ma) + ")\np=subprocess.Popen(['python','-u','chay_p14.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')\nfor d in p.stdout: print(d[:4000].rstrip(),flush=True)\nprint('ma thoat',p.wait())"
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'p14_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
