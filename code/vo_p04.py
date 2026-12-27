# p04: kiem doc lap du_lieu/gionggia/data.csv. Chay: python -X utf8 khai_tu/vo_p04.py  (khong in uid)
import csv,re,collections as c,numpy as np,hashlib,os
p=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','du_lieu','gionggia','data.csv')
print('sha256',hashlib.sha256(open(p,'rb').read()).hexdigest()[:16])
R=list(csv.DictReader(open(p,encoding='utf-8',newline='')))
C=list(R[0]);print('dong',len(R),'cot',C)
for k in C:
    v=[r[k] for r in R];u=c.Counter(v);print(k,'| khac nhau',len(u),'| trong',sum(not (x or '').strip() for x in v),'|',u.most_common(5) if k not in('uid',) else '(an uid)')
print('dong thua cot',sum(None in r for r in R),'dong trung hoan toan',len(R)-len({tuple(r.values()) for r in R}))
k=lambda r:(r['uid'],r['attack_id'],r['filename']);u=c.Counter(map(k,R));print('nguoi-doan lap: luot thua',sum(v-1 for v in u.values()),'cap',sum(v>1 for v in u.values()))
ur=c.Counter((r['uid'],r['rounds_played']) for r in R);print('trung (uid,rounds)',sum(v-1 for v in ur.values()))
print('nhan x quyet dinh x may',c.Counter((r['true_label'],r['user_decision'],r['ml_decision']) for r in R))
src=lambda r:'ASV5' if r['attack_id'].startswith('ASVSpoof5') else 'dev01' if r['attack_id'].startswith('dev01') else 'khac'
print('nguon x nhan',c.Counter((src(r),r['true_label']) for r in R))
print('attack cua that',c.Counter(r['attack_id'] for r in R if r['true_label']=='real').most_common(12))
n=np.array(sorted(c.Counter(r['uid'] for r in R).values()));print('nguoi',len(n),'luot/nguoi tv',np.median(n),'max',n.max(),'top10 chiem',n[-10:].sum()/n.sum(),'1 luot',(n==1).sum())
try:
    rp=np.array([int(r['rounds_played']) for r in R]);print('rounds min/tv/max',rp.min(),np.median(rp),rp.max())
except ValueError as e: print('rounds loi',e)
print('\n== THU TU LUOT, TRUNG SO LUOT')
by=c.defaultdict(list)
for i,r in enumerate(R): r['i']=i;r['n']=int(r['rounds_played']);by[r['uid']].append(r)
dup=[x for x in by.values() if len({r['n'] for r in x})<len(x)]
print('nguoi co so luot trung',len(dup),'| luot trong nhom do',sum(map(len,dup)))
print('nguoi co lo hong (max > so dong)',sum(max(r['n'] for r in x)>len(x) for x in by.values()),'| khong bat dau tu 1',sum(min(r['n'] for r in x)>1 for x in by.values()))
print('tong luot thieu',sum(max(r['n'] for r in x)-len({r['n'] for r in x}) for x in by.values()))
# cung nguoi, cung so luot: hai dong noi gi?
g=c.defaultdict(list);[g[r['uid'],r['n']].append(r) for r in R];z=[v for v in g.values() if len(v)>1]
print('cap trung so luot',len(z),'cung doan',sum(len({(r['attack_id'],r['filename']) for r in v})==1 for v in z),'dong ke nhau',sum(abs(v[0]['i']-v[1]['i'])==1 for v in z))
print('file co xep theo uid,luot?',sum((R[i]['uid'],R[i]['n'])<=(R[i+1]['uid'],R[i+1]['n']) for i in range(len(R)-1)),'/',len(R)-1)
rep=[v for v in (lambda q:[q[k].append(r) or 0 for r in R for k in [(r['uid'],r['attack_id'],r['filename'])]] and q)(c.defaultdict(list)).values() if len(v)>1]
print('cap nghe lai',len(rep),'doi y',sum(len({r['user_decision'] for r in v})>1 for v in rep),'khoang cach luot',sorted(max(r['n'] for r in v)-min(r['n'] for r in v) for v in rep))
print('may tra loi khac nhau tren cung doan',sum(len(s)>1 for s in (lambda q:[q[r['attack_id'],r['filename']].add(r['ml_decision']) for r in R] and q)(c.defaultdict(set)).values()))
print('\n== THEO SO LUOT (hoc trong luc choi?)')
f=lambda v:'%.3f (%d)'%(np.mean(v),len(v)) if len(v) else '-'
for a,b in((1,1),(2,3),(4,6),(7,10),(11,20),(21,50),(51,100),(101,9999)):
    s=[r for r in R if a<=r['n']<=b];print(a,b,'gia bi lua',f([r['user_decision']=='real' for r in s if r['true_label']=='fake']),'| that bi noi gia',f([r['user_decision']=='fake' for r in s if r['true_label']=='real']),'| ti le gia',f([r['true_label']=='fake' for r in s]))
print('trong cung nguoi >=30 luot: 10 luot dau vs luot 21-30, gia bi lua')
s=[x for x in by.values() if len(x)>=30];q=lambda x,a,b:[r['user_decision']=='real' for r in x if a<=r['n']<=b and r['true_label']=='fake']
d=np.array([np.mean(q(x,21,30))-np.mean(q(x,1,10)) for x in s if q(x,21,30) and q(x,1,10)]);print(len(d),d.mean().round(3),'+-',(1.96*d.std()/len(d)**.5).round(3))
print('\n== SAU MOT LUOT SAI/DUNG (dau hieu bao dap an?)')
t=c.defaultdict(list)
for x in by.values():
    x=sorted(x,key=lambda r:r['n']);m=np.mean([r['user_decision']=='real' for r in x])
    for a,b in zip(x,x[1:]):
        if b['n']==a['n']+1: t[a['true_label'],a['user_decision']].append((b['user_decision']=='real')-(m*len(x)-(a['user_decision']=='real')-(b['user_decision']=='real'))/max(len(x)-2,1))
for k_,v in sorted(t.items()): print('luot truoc that/chon',k_,'-> P(noi that) luot sau tru muc rieng %.3f +- %.3f n=%d'%(np.mean(v),1.96*np.std(v)/len(v)**.5,len(v)))
print('\n== GIA MLAAD')
K=[r for r in R if r['true_label']=='fake' and src(r)=='khac'];W=[r for r in K if r['attack_id']!='InTheWild']
for t_,Q in(('vo1 dang dung',K),('bo InTheWild',W)): print(t_,'luot',len(Q),'cong cu',len({r['attack_id'] for r in Q}),'doan',len({(r['attack_id'],r['filename']) for r in Q}),'nguoi',len({r['uid'] for r in Q}),'bi lua %.3f'%np.mean([r['user_decision']=='real' for r in Q]),'nguoi >=5 luot',sum(v>=5 for v in c.Counter(r['uid'] for r in Q).values()))
n=c.Counter(r['attack_id'] for r in W);print('cong cu >=100/50/30 luot',*[sum(v>=q for v in n.values()) for q in(100,50,30)],'| luot nam o cong cu >=100',sum(v for v in n.values() if v>=100))
m=c.Counter((r['attack_id'],r['filename']) for r in W);print('doan nghe 1/2/>=3 lan',[sum(v==1 for v in m.values()),sum(v==2 for v in m.values()),sum(v>2 for v in m.values())])
F=c.defaultdict(set);[F[r['filename']].add(r['attack_id']) for r in W];u=c.Counter(r['filename'] for r in W)
print('ten tep (cau doc) khac nhau',len(F),'| o >=2 cong cu',sum(len(v)>1 for v in F.values()),'max cong cu',max(map(len,F.values())),'| luot co cau nam o >=2 cong cu %.3f'%(sum(u[k_] for k_,v in F.items() if len(v)>1)/len(W)))
bk=lambda s:re.sub(r'_\d+(_\w+)?_f\d+\.wav$','',s);print('sach',len({bk(x) for x in F}),'top',c.Counter(bk(r['filename']) for r in W).most_common(6));print('ten tep la',c.Counter(r['attack_id'] for r in W if not re.search(r'_f\d+\.wav$',r['filename'])).most_common(8))
rf={r['filename'] for r in R if r['true_label']=='real'};print('ten tep gia trung ten tep that',len(set(F)&rf))
print('nguoi nghe cung cau o >1 cong cu, luot',sum(v-1 for v in c.Counter((r['uid'],r['filename']) for r in W).values() if v>1))
print('\n== LO THU: cong cu it luot (~30) va nhieu luot (~350)')
big={a for a,v in n.items() if v>=150}
for t_,cd in(('nhieu',lambda r:r['attack_id'] in big),('it',lambda r:r['attack_id'] not in big)):
    s=[r for r in W if cd(r)];print(t_,'cong cu',len({r['attack_id'] for r in s}),'luot',len(s),'nguoi',len({r['uid'] for r in s}),'bi lua',f([r['user_decision']=='real' for r in s]),'may bi lua',f([r['ml_decision']=='real' for r in s]))
both=len({r['uid'] for r in W if r['attack_id'] in big}&{r['uid'] for r in W if r['attack_id'] not in big});print('nguoi nghe ca hai lo',both)
print('\n== HO MO HINH (p04 tu xep theo ten; can doi chieu cot architecture trong meta.csv)')
HO=[('LJSpeech-coqui',r'ljspeech|optispeech'),('tacotron-khac',r'tacotron|capacitron'),('bark',r'bark'),('xtts',r'xtts_v|vixtts'),('tortoise',r'tortoise'),('llasa',r'llasa'),('parler',r'parler'),('vibevoice',r'vibevoice'),('qwen',r'qwen'),('moss',r'moss'),('index',r'index-tts'),('neutts',r'neutts'),('kitten',r'kitten'),('voxcpm',r'voxcpm'),('minimax',r'minimax'),('resemble',r'chatterbox|resemble'),('dia',r'nari dia'),('soprano',r'soprano'),('fish',r'fish|openaudio'),('f5-e2',r'^e2-tts|^f5-tts'),('melo-openvoice',r'melotts|openvoice'),('orpheus',r'orpheus|veena|maya1|kani')]
def ho(a):
    for t_,p_ in HO:
        if re.search(p_,a.lower()): return t_
    return a
H=c.defaultdict(set);[H[ho(a)].add(a) for a in n];print('cong cu',len(n),'-> ho',len(H));nhieu={h_:sorted(v) for h_,v in H.items() if len(v)>1}
for h_,v in nhieu.items(): print(' ',h_,len(v),'cong cu',sum(n[a] for a in v),'luot |',', '.join('%s %.2f'%(a[-22:],np.mean([r['user_decision']=='real' for r in W if r['attack_id']==a])) for a in v))
print('luot thuoc ho co >=2 cong cu %.3f'%(sum(n[a] for v in nhieu.values() for a in v)/len(W)))
U_=sorted(n);sib=[]
for sd in range(20):
    pm=np.random.default_rng(sd).permutation(U_);fo={a:i%10 for i,a in enumerate(pm)};s_=[r for r in W if any(fo[b]!=fo[r['attack_id']] for b in H[ho(r['attack_id'])]-{r['attack_id']})];sib.append(len(s_)/len(W))
print('chia 10 nhom theo cong cu (20 hat giong): luot thu co ho hang nam trong tap hoc %.3f'%np.mean(sib))
def auc(y,s):
    u_,iv,ct=np.unique(s,return_inverse=True,return_counts=True);rk=(np.cumsum(ct)-(ct-1)/2)[iv];a=y.sum();return (rk[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
y=np.array([r['user_decision']=='real' for r in W],int);A=np.array([r['attack_id'] for r in W]);Fh=np.array([ho(a) for a in A]);G=np.array([r['uid'] for r in W])
# thoi quen: chi luot truoc / nhin ca tuong lai
P={}
for x in by.values():
    tot=sum(r['user_decision']=='real' for r in x);s0=0
    for j,r in enumerate(sorted(x,key=lambda r:(r['n'],r['i']))):
        v=r['user_decision']=='real';P[r['i']]=((s0+1.23)/(j+3),(tot-v+1.23)/(len(x)+2),j);s0+=v
past=np.array([P[r['i']][0] for r in W]);loo=np.array([P[r['i']][1] for r in W]);print('AUC thoi quen: chi luot truoc %.3f | bo chinh no, nhin ca luot sau (kieu vo1) %.3f'%(auc(y,past),auc(y,loo)))
sm=lambda g:{k_:(y[g==k_].sum(),(g==k_).sum()) for k_ in np.unique(g)};sa,sh=sm(A),sm(Fh);p0=y.mean()
tool=np.array([(sa[a][0]-v+10*p0)/(sa[a][1]-1+10) for a,v in zip(A,y)]);fam=np.array([(sh[h_][0]-sa[a][0]+10*p0)/(sh[h_][1]-sa[a][1]+10) for a,h_ in zip(A,Fh)])
lo=lambda p_:np.log(p_/(1-p_));i2=np.array([len(H[h_])>1 for h_ in Fh])
print('AUC ti le lua cua cong cu ANH EM (bo chinh cong cu do), tren luot co anh em: %.3f n=%d | trung binh chinh cong cu (oracle) %.3f'%(auc(y[i2],fam[i2]),i2.sum(),auc(y,tool)))
b1,b2=lo(past),lo(past)+lo(tool);print('oracle: thoi quen truoc %.3f -> + biet san muc cong cu %.3f'%(auc(y,b1),auc(y,b2)))
rg=np.random.default_rng(0)
for t_,gr in(('cong cu',A),('ho',Fh),('nguoi',G)):
    ix=[np.where(gr==a)[0] for a in np.unique(gr)];d=[]
    for _ in range(300): j=np.concatenate([ix[i] for i in rg.integers(0,len(ix),len(ix))]);d.append(auc(y[j],b2[j])-auc(y[j],b1[j]))
    print('  do rong khoang 95%% cua chenh AUC, lay lai theo %s (%d don vi): +-%.3f'%(t_,len(ix),(np.percentile(d,97.5)-np.percentile(d,2.5))/2))
print('\n== CAU 2 tinh lai')
rk=lambda v:(lambda u_,iv,ct:(np.cumsum(ct)-(ct-1)/2)[iv])(*np.unique(v,return_inverse=True,return_counts=True))
sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
for t_,Q in(('co InTheWild',K),('bo InTheWild',W)):
    q_=c.defaultdict(list);[q_[r['attack_id']].append((r['user_decision']=='real',r['ml_decision']=='real')) for r in Q];z_={a:np.mean(v,0) for a,v in q_.items() if len(v)>=100};k_=list(z_);M_=np.array([z_[a] for a in k_]);o=[]
    fs=[[i for i,a in enumerate(k_) if ho(a)==h_] for h_ in {ho(a) for a in k_}]
    for ds in([[i] for i in range(len(k_))],fs):
        d=[]
        for _ in range(2000): j=[i for q2 in rg.integers(0,len(ds),len(ds)) for i in ds[q2]];d.append(sp(M_[j,0],M_[j,1]))
        o.append('[%.2f; %.2f] (%d don vi)'%(*np.nanpercentile(d,[2.5,97.5]),len(ds)))
    print(t_,len(k_),'cong cu Spearman %.2f'%sp(M_[:,0],M_[:,1]),'theo cong cu',o[0],'theo ho',o[1],'| may 0%% o %d cong cu'%(M_[:,1]==0).sum())
v_=c.defaultdict(set);[v_[r['attack_id'],r['filename']].add(r['ml_decision']) for r in W];mm=[k_ for k_,v in m.items() if v>1];print('doan nghe >=2 lan ma may doi y',sum(len(v_[k_])>1 for k_ in mm),'/',len(mm))
print('\n== GIONG LJSpeech: that chiem',sum(r['attack_id']=='LJSpeech' for r in R),'/',sum(r['true_label']=='real' for r in R),'luot that')
lj=[r for r in W if ho(r['attack_id'])=='LJSpeech-coqui'];seen=set();z=c.defaultdict(list)
for x in by.values():
    s0=0
    for r in sorted(x,key=lambda r:(r['n'],r['i'])):
        if r['true_label']=='fake' and src(r)=='khac' and r['attack_id']!='InTheWild': z['LJ' if ho(r['attack_id'])=='LJSpeech-coqui' else 'khac','da nghe LJ that' if s0 else 'chua'].append(r['user_decision']=='real')
        s0+=r['attack_id']=='LJSpeech'
for k_,v in sorted(z.items()): print(k_,f(v))
print('nhan that: ten tep mau',{a:c.Counter(re.sub(r'\d+','#',r['filename'])[:14] for r in R if r['attack_id']==a and r['true_label']=='real').most_common(3) for a in('LJSpeech','-','InTheWild')})
print('\n== THUOC DO CHIA NGUOI MOI: luot 1-10 dau',sum(r['n']<=10 for r in W),'| nguoi co 1 luot gia',sum(v==1 for v in c.Counter(G).values()))
print('\n== V1 tinh lai (bo InTheWild; thoi quen chi luot truoc) va cung cau khac cong cu')
U2,ai=np.unique(A,return_inverse=True);X=np.c_[lo(past),np.log1p([r['n'] for r in W]),np.eye(len(U2))[ai]];e=y-X@np.linalg.solve(X.T@X+1e-3*np.eye(X.shape[1]),X.T@y)
def cap(key,ok):
    d=c.defaultdict(list);[d[key(r)].append(i) for i,r in enumerate(W)];S=[]
    for v in d.values():
        z=[e[i]*e[j] for q_,i in enumerate(v) for j in v[:q_] if G[i]!=G[j] and ok(i,j)]
        if z: S.append((sum(z),len(z)))
    S=np.array(S);b=[(lambda j:S[j,0].sum()/S[j,1].sum())(rg.integers(0,len(S),len(S))) for _ in range(1000)]
    return 'cap %d nhom %d tuong quan %.3f [%.3f; %.3f]'%(S[:,1].sum(),len(S),S[:,0].sum()/S[:,1].sum()/e.var(),*np.percentile(b,[2.5,97.5])/e.var())
print('cung doan:',cap(lambda r:(r['attack_id'],r['filename']),lambda i,j:True));print('cung cau, khac cong cu:',cap(lambda r:r['filename'],lambda i,j:A[i]!=A[j]))
print('luot dau tien cua nguoi (chua co thoi quen) %.3f'%np.mean([P[r['i']][2]==0 for r in W]),'| co <3 luot truoc %.3f'%np.mean([P[r['i']][2]<3 for r in W]))
B=c.defaultdict(list);[B[bk(r['filename'])].append(r['user_decision']=='real') for r in W];print('theo sach',{k_:f(v) for k_,v in sorted(B.items(),key=lambda t:-len(t[1]))})
print('\n== SAU LAM SACH')
s0=set();Z=[]
for r in sorted(R,key=lambda r:(r['uid'],r['n'],r['i'])):
    k_=(r['uid'],r['attack_id'],r['filename']);
    if k_ not in s0 and src(r)=='khac' and r['true_label']=='fake' and r['attack_id']!='InTheWild': Z.append(r)
    s0.add(k_)
print('bo InTheWild gia va luot nghe lai: luot',len(Z),'(bo nghe lai',len(W)-len(Z),') cong cu',len({r['attack_id'] for r in Z}),'ho',len({ho(r['attack_id']) for r in Z}),'nguoi',len({r['uid'] for r in Z}),'doan',len({(r['attack_id'],r['filename']) for r in Z}),'bi lua',sum(r['user_decision']=='real' for r in Z))
du={x[0]['uid'] for x in dup};print('neu bo them 47 nguoi co so luot trung: luot',sum(r['uid'] not in du for r in Z))
hz=c.Counter(ho(r['attack_id']) for r in Z);print('ho >=100 luot',sum(v>=100 for v in hz.values()),'| ho lon nhat',hz.most_common(4))
