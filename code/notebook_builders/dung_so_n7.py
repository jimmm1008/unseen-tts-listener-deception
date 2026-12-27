"""P11: N7 (co trong ke hoach, chua chay vi luc do chua co diem). N4-N7 la hau nghiem. Khong sua phan_tich.py."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
chay = """open('/kaggle/temp/vo/chay_p11.py','w').write('''import sys, json, numpy as np, phan_tich as P
def moi(s):
    d = s.d2; phu = float(np.isfinite(s.T['tc'][d['seg']]).any(1).mean()); print('P11 phu 12 dac trung', phu, len(d['y']), flush=True)
    if phu < .95: sys.exit('DUNG: do phu duoi 0,95')
    n2, F = s.cv('ho', d, ['N2', 'N4']); O, F = s.cv('N7', d, ['N7'], ban_do=s.ban_do); hoi = s.hai(d)
    for ten, x, y in (('N7-N2', O['N7'], n2['N2']), ('N4-N7', n2['N4'], O['N7']), ('N4-N2', n2['N4'], n2['N2'])): print('P11', ten, json.dumps(P.so_cap(d['y'], x, y, F, hoi), default=float), flush=True)
    for ten, v in (('N2', n2['N2']), ('N4', n2['N4']), ('N7', O['N7'])):
        q = []; c = P.chi_so(d['y'], v, F, d['A'], q); print('P11 CHISO', ten, json.dumps(c, default=float), flush=True); print('P11 HIEUCHINH', ten, json.dumps(q, default=float), flush=True)
P.Lan.rq2 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/working/lan11', '--da_kiem_log', '--viec', 'kiem', 'rq2']
P.main()
''')
p=subprocess.Popen(['python','-u','chay_p11.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')
for d in p.stdout: print(d[:3000].rstrip())
print('ma thoat',p.wait())"""
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'n7_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
