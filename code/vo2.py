import os,re,csv,json,time,wave,io,collections as co,numpy as np,urllib.request as u,urllib.parse as q,torch
from concurrent.futures import ThreadPoolExecutor
t0=time.time();W='/kaggle/working/';HF='https://huggingface.co/';DS='datasets/mueller91/MLAAD'
from kaggle_secrets import UserSecretsClient
TK=UserSecretsClient().get_secret('HF_TOKEN').strip()
class NR(u.HTTPRedirectHandler):
    def redirect_request(s,r,f,c,m,h,n):
        z=super().redirect_request(r,f,c,m,h,n)
        if z and q.urlparse(n).hostname!='huggingface.co': z.headers.pop('Authorization',None)
        return z
OP=u.build_opener(NR)
def tai(U,auth=True,lan=6):
    for i in range(lan):
        try: return OP.open(u.Request(U,headers={'Authorization':'Bearer '+TK} if auth else {}),timeout=60).read()
        except Exception as e:
            er=str(e)
            if '404' in er: return None
            time.sleep(3*2**i if '429' in er else 1+i)
    print('hong',U[-60:],er,flush=True)
R=list(csv.DictReader(io.StringIO(tai(HF+'datasets/mueller91/human-perception-audio-deepfake-2026/resolve/5b8c87d214b883ccd6df98e7516bcae6d5b2e539/data.csv',False).decode())))
R.sort(key=lambda r:(r['uid'],int(r['rounds_played'])));tr=co.defaultdict(lambda:[0,0])
for r in R: a=tr[r['uid']];r['tq'],r['n']=(a[0]+3*.43)/(a[1]+3),a[1];a[0]+=r['user_decision']=='real';a[1]+=1
ch=lambda x:re.sub('[^a-z0-9]','',x.lower());M={ch(d['path'].split('/')[-1]):d['path'] for d in json.loads(tai(HF+'api/'+DS+'/tree/main/fake/en?limit=1000'))}
K=[r for r in R if r['true_label']=='fake' and not r['attack_id'].startswith(('ASVSpoof5','dev01')) and ch(r['attack_id']) in M]
for r in K: r['p']=M[ch(r['attack_id'])]+'/'+r['filename']
D=sorted({r['p'].rsplit('/',1)[0] for r in K});print('luot',len(K),'cong cu',len(D),flush=True)
def cay(d):
    o={};U=HF+'api/'+DS+'/tree/main/'+q.quote(d)+'?limit=1000';c=None
    for _ in range(6):
        for i in range(6):
            try: f=OP.open(u.Request(U,headers={'Authorization':'Bearer '+TK}),timeout=60);break
            except Exception as e: time.sleep(2**i)
        o.update({x['path']:x['size'] for x in json.loads(f.read())});m=re.search(r'<([^>]+)>; rel="next"',f.headers.get('Link') or '')
        if not m: break
        U=m.group(1)
    return o
with ThreadPoolExecutor(8) as ex: S={k:v for o in ex.map(cay,D) for k,v in o.items()}
P=sorted({r['p'] for r in K if r['p'] in S});rg=np.random.default_rng(0);P=[P[i] for i in rg.permutation(len(P))];cs=np.cumsum([S[p] for p in P]);P=P[:int((cs<4.8e9).sum())];print('doan co tren kho',len(cs),'tai',len(P),'GB',round(sum(S[p] for p in P)/1e9,2),round(time.time()-t0),flush=True)
TX={}
def meta(d):
    b=tai(HF+DS+'/resolve/main/'+q.quote(d)+'/meta.csv');o={}
    if b:
        t=b.decode('utf8','replace');l=csv.DictReader(io.StringIO(t),delimiter='|' if t[:300].count('|')>2 else ',')
        for r in l:
            f=next((v for k,v in r.items() if k and 'path' in k and 'orig' not in k and v),None);x=next((v for k,v in r.items() if k and 'transcript' in k),'')
            if f: o[d+'/'+os.path.basename(f)]=x or ''
    return o
with ThreadPoolExecutor(8) as ex: [TX.update(o) for o in ex.map(meta,D)]
print('doan co loi',sum(p in TX for p in P),'/',len(P),flush=True)
import soundfile as sf,torchaudio
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(os.cpu_count());dev='cuda' if torch.cuda.is_available() else 'cpu';print(dev,os.cpu_count());WM=AutoModel.from_pretrained('microsoft/wavlm-base').to(dev).eval()
def doc(p):
    b=tai(HF+DS+'/resolve/main/'+q.quote(p))
    if b is None: return None
    try: x,s=sf.read(io.BytesIO(b),dtype='float32',always_2d=True)
    except Exception: return None
    x=torch.tensor(x.mean(1));L=len(x)/s;x=torchaudio.functional.resample(x[:s*8],s,16000) if s!=16000 else x[:128000];x=x/(x.abs().max()+1e-6)*.7
    return p,L,s,x if len(x)>=8000 else torch.nn.functional.pad(x,(0,8000-len(x)))
E={};last=time.time()
with ThreadPoolExecutor(16) as ex,torch.inference_mode():
    for i in range(0,len(P),192):
        z=sorted([a for a in ex.map(doc,P[i:i+192]) if a],key=lambda a:len(a[3]))
        for j in range(0,len(z),12):
            b=z[j:j+12];n=max(len(a[3]) for a in b);X=torch.stack([torch.nn.functional.pad(a[3],(0,n-len(a[3]))) for a in b]).to(dev);H=torch.stack(WM(X,output_hidden_states=True).hidden_states[1:]).mean(0).float()
            for a,h in zip(b,H): m=h[:max(1,int(len(a[3])/n*len(h)))];E[a[0]]=(a[1],a[2],torch.cat([m.mean(0),m.std(0,unbiased=False)]).cpu().numpy())
        if i%960==0: print('tieng',len(E),round(time.time()-t0),flush=True)
        if time.time()-last>600: last=time.time();np.savez(W+'tieng.npz',k=list(E),e=np.stack([v[2] for v in E.values()]))
np.savez(W+'tieng.npz',k=list(E),L=[v[0] for v in E.values()],s=[v[1] for v in E.values()],e=np.stack([v[2] for v in E.values()]))
del WM;tk=AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2');MM=AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').eval();ks=list(E);TE={}
with torch.inference_mode():
    for i in range(0,len(ks),128):
        b=tk([TX.get(k,'') for k in ks[i:i+128]],padding=True,truncation=True,max_length=96,return_tensors='pt');h=MM(**b).last_hidden_state;m=b.attention_mask[...,None];TE.update(zip(ks[i:i+128],((h*m).sum(1)/m.sum(1)).numpy()))
K=[r for r in K if r['p'] in E];y=np.array([r['user_decision']=='real' for r in K],int);A=np.array([r['attack_id'] for r in K]);G=np.array([r['uid'] for r in K]);lo=lambda p:np.log(p/(1-p))
B=np.array([[lo(r['tq']),lo(r['tq'])*min(r['n'],20)/20,np.log1p(r['n']),np.log(E[r['p']][0]+.1),E[r['p']][0],np.log1p(len(TX.get(r['p'],''))),len(TX.get(r['p'],''))/max(E[r['p']][0],.3),sum(c in ',.;:?!"' for c in TX.get(r['p'],''))] for r in K]);AU=np.stack([E[r['p']][2] for r in K]);SR=np.log([[E[r['p']][1]] for r in K]);TT=np.stack([TE[r['p']] for r in K])
print('V0 luot',len(K),'cong cu',len(set(A)),'nguoi',len(set(G)),'lua duoc',y.mean().round(3),flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score as auc
def z(X,t,k=None,h=1.):
    X=StandardScaler().fit(X[t]).transform(X)
    if k: p=PCA(k,random_state=0).fit(X[t]);X=p.transform(X);X=X/X[t].std()
    return X*h
def bo(t): b,x,a=z(B,t),z(TT,t,32),z(np.c_[AU],t,128);return {'thoi quen':b[:,:3],'moc: quen+do dai+loi':np.c_[b,x],'am thanh + moc':np.c_[b,x,a],'chi am thanh':a}
CS=[.0003,.001,.003,.01,.03,.1];fit=lambda X,t,v,c:LogisticRegression(C=c,max_iter=300).fit(X[t],y[t]).predict_proba(X[v])[:,1]
def chia(u,n,s): p=np.random.default_rng(s).permutation(u);return {a:i%n for i,a in enumerate(p)}
f=chia(np.unique(A),10,0);F=np.array([f[a] for a in A]);O={}
for k in range(10):
    t,v=np.where(F!=k)[0],np.where(F==k)[0];g=chia(np.unique(A[t]),4,1);I=np.array([g.get(a,-1) for a in A]);sc=co.defaultdict(lambda:np.zeros(len(CS)))
    for j in range(4):
        t1,v1=np.where((I>=0)&(I!=j))[0],np.where(I==j)[0]
        for n,X in bo(t1).items(): sc[n]+=[auc(y[v1],fit(X,t1,v1,c)) for c in CS]
    for n,X in bo(t).items(): O.setdefault(n,np.zeros(len(y)))[v]=lo(np.clip(fit(X,t,v,CS[int(sc[n].argmax())]),1e-4,1-1e-4))
    print('nhom',k,round(time.time()-t0),flush=True)
O['may do san co']=np.array([r['ml_decision']=='real' for r in K],float);m='moc: quen+do dai+loi';c='am thanh + moc'
from scipy.stats import spearmanr
U,n=np.unique(A,return_counts=True);U=U[n>=100];th=[y[A==a].mean() for a in U]
for k,s in O.items(): print('%-24s AUC %.3f | hang cong cu %.2f (%d)'%(k,auc(y,s),spearmanr(th,[s[A==a].mean() for a in U])[0],len(U)))
r=np.random.default_rng(0)
for ten,gr in (('cong cu',A),('nguoi',G)):
    ix=[np.where(gr==a)[0] for a in np.unique(gr)]
    for x in (m,'may do san co'):
        d=[]
        for _ in range(1000): j=np.concatenate([ix[i] for i in r.integers(0,len(ix),len(ix))]);d.append(auc(y[j],O[c][j])-auc(y[j],O[x][j]))
        print('>> %s hon %s, lay lai theo %s: %.3f [%.3f; %.3f]'%(c,x,ten,auc(y,O[c])-auc(y,O[x]),*np.percentile(d,[2.5,97.5])))
np.savez(W+'vo_du_doan.npz',y=y,A=A,G=G,**{re.sub(r'\W+','_',k):v for k,v in O.items()});print('XONG VO2',round(time.time()-t0))
