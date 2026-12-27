"""Muc 14: thu lai tren doan de danh, DUNG MOT LAN. Khong sua phan_tich.py. Can them Output cua an earlier private notebook (nhung_moi.npz, nhung_kiem.npz)."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); so = json.load(open(os.path.join(D, 'phep3_kaggle.ipynb'), encoding='utf-8')); S = [''.join(c['source']) for c in so['cells']]
dau = S[2][:S[2].index("for x in ('tieng.npz'")] + """n=lambda p: len(np.load(p)['k'])
for x in ('tieng.npz','vo_du_doan.npz','loi.npz','nhung_moi.npz','nhung_kiem.npz'):
    p=CO[x]; p=max(p,key=n) if x!='vo_du_doan.npz' else p[0]; print('MOI TEP',x,CO[x],n(p) if x!='vo_du_doan.npz' else ''); os.path.exists(V+'/'+x) or os.symlink(p,V+'/'+x)
"""
chay = """import json
def lenh(v):
    p=subprocess.Popen(['python','-u','phan_tich.py','--vao',V,'/kaggle/temp/vo','--ra','/kaggle/working/lan14','--da_kiem_log','--viec',*v],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/kaggle/temp/vo')
    for d in p.stdout: print(d[:3000].rstrip(),flush=True)
    print('ma thoat',p.wait(),flush=True)
lenh(['kiem']); o=json.load(open('/kaggle/working/lan14/01_hop_le.json')).get('lo_1_so_V2') or {}
nm=n(V+'/nhung_moi.npz'); print('MOI CONG',json.dumps(o),'doan moi',nm,'/ 3004',flush=True)
if o.get('doan',0)>=190 and o.get('tuong_quan_trung_vi',0)>=.99:
    lenh(['kiem','moi']); r=json.load(open('/kaggle/working/lan14/07_doan_moi.json'))
    for t,x in r.items(): print('MOI KQ',t,json.dumps(x),flush=True)
    try:   # chi dem, khong lien quan phep thu
        z=np.load(V+'/vo_du_doan.npz'); cu={str(x) for x in z['G']}; cc={str(x) for x in z['A']}
        for t in os.listdir('/kaggle/working/lan14'):
            if t.startswith('dd_doan_moi_'):
                q=np.load('/kaggle/working/lan14/'+t); u={str(x) for x in q['uid']}; c={str(x) for x in q['attack_id']}; print('MOI DEM',t,'luot',len(q['y']),'nguoi',len(u),'da co o tap chinh',len(u&cu),'cong cu',len(c),'da co',len(c&cc),flush=True)
    except Exception as e: print('MOI DEM loi',e,flush=True)
else: print('MOI DUNG: khong qua cong 200 doan, khong mo AUC')"""
O = [S[0], S[1], dau, chay]
for s in O: compile('\n'.join(l for l in s.splitlines() if l[:1] not in '!%'), 'o', 'exec')
json.dump(dict(cells=[dict(cell_type='code', execution_count=None, metadata={'trusted': True}, outputs=[], source=s.splitlines(True)) for s in O], metadata=so['metadata'], nbformat=4, nbformat_minor=4), open(os.path.join(D, 'moi_kaggle.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False)
print(dau[-900:])
