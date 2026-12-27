# RQ2: hai cach tinh trung binh, truoc va sau khi bo luot nghe lai. Run from the repository root
import csv,collections as c,numpy as np
R=list(csv.DictReader(open('data/data.csv',encoding='utf-8')))
F=sorted([r for r in R if r['true_label']=='fake' and not r['attack_id'].startswith(('ASVSpoof5','dev01','InTheWild'))],key=lambda r:(r['uid'],int(r['rounds_played'])))
def rk(x):
    u,i,n=np.unique(x,return_inverse=True,return_counts=True);e=np.cumsum(n);return (e-(n-1)/2)[i]
f=lambda m:np.corrcoef(rk(m[:,0]),rk(m[:,1]))[0,1]
def bao(ten,K):
    t=c.defaultdict(list);[t[r['attack_id']].append((r['user_decision']=='real',r['ml_decision']=='real')) for r in K]
    v=[np.array(x,float) for x in t.values() if len(x)>=100];M=np.array([x.mean(0) for x in v]);A=np.concatenate(v)
    g=np.random.default_rng(0);b=[f(M[g.integers(0,len(M),len(M))]) for _ in range(2000)]
    print(ten,'| luot',len(K),'| cong cu',len(M),'| Spearman %.3f [%.3f; %.3f]'%(f(M),*np.percentile(b,[2.5,97.5])),'| TB theo cong cu nguoi %.4f may %.4f'%tuple(M.mean(0)),'| TB theo luot nguoi %.4f may %.4f'%tuple(A.mean(0)))
bao('chua loc nghe lai',F)
s=set();K=[r for r in F if (k:=(r['uid'],r['attack_id'],r['filename'])) not in s and not s.add(k)];bao('chi lan dau',K)
