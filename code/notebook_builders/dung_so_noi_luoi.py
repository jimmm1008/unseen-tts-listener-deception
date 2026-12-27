"""P9 (HAU NGHIEM, viet sau khi thay ket qua): noi luoi C len 0,3; 1; 3 cho MOI mo hinh trong phep 3 (N2, N4, N5, N6, hai moc A5).
Khong sua phan_tich.py: nap ma da khoa, tai tao V2 bang luoi cu, roi moi doi CS truoc phep3. Khong thay ket qua chinh."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
chay = """open('/kaggle/temp/vo/chay_p9.py','w').write('''import sys, phan_tich as P
goc = P.Lan.phep3
def moi(s):
    P.CS[:] = [.0003, .001, .003, .01, .03, .1, .3, 1., 3.]; print('LUOI', P.CS, flush=True); return goc(s)
P.Lan.phep3 = moi
sys.argv = ['phan_tich.py', '--vao', '/kaggle/temp/vo/vao3', '/kaggle/temp/vo', '--ra', '/kaggle/working/lan9', '--da_kiem_log', '--viec', 'kiem', 'phep3']
P.main()
''')
p=subprocess.Popen(['python','-u','chay_p9.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')
for d in p.stdout: print(d[:900].rstrip())
print('ma thoat',p.wait())
import json, collections
r=json.load(open('/kaggle/working/lan9/05_phep_3.json'))
for k,v in r.items(): print('P9',k,json.dumps(v)[:800])
c=collections.defaultdict(list)
for x in csv.DictReader(open('/kaggle/working/lan9/cau_hinh_phep3.csv',encoding='utf-8')): c[x['mo_hinh']].append((x['cau_hinh'],x['canh_bao_ngoai']))
print('P9 CAUHINH',dict(c)); print(open('/kaggle/working/lan9/chi_so_phep3.csv',encoding='utf-8').read())"""
O = [S[0], S[1], S[2], chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'noi_luoi_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
