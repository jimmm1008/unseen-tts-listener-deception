"""Ve Fig. 1 (tong quan) va Fig. 3 (muc tang AUC) bang SVG roi xuat PNG qua Edge chay an. Khong can thu vien ngoai.
So trong Fig. 3 chep tu the results log. Run from the repository root: python -X utf8 code/figures/figures_1_and_3.py"""
import subprocess,tempfile,os,html
E=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
INK,BLUE,OR,GR='#1b2733','#1f5fae','#c2541b','#5b6b7a'
def T(x,y,s,n=15,w=400,c=INK,a='start'): return f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{w}" fill="{c}" text-anchor="{a}">{html.escape(s)}</text>'
def B(x,y,w,h,ls,fill='#fff',st='#9aa5b1',sw=1.5):
    o=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{st}" stroke-width="{sw}"/>'
    y0=y+h/2-(len(ls)-1)*9.5+5
    for i,l in enumerate(ls): o+=T(x+w/2,y0+19*i,l,15 if i==0 else 13.5,700 if i==0 else 400,INK,'middle')
    return o
def A(*p): return '<polyline points="'+' '.join(f'{a},{b}' for a,b in p)+'" fill="none" stroke="#5b6b7a" stroke-width="1.8" marker-end="url(#m)"/>'
def xuat(ten,W,H,s):
    d=tempfile.mkdtemp();f=os.path.join(d,'h.html')
    open(f,'w',encoding='utf8').write(f'<html><meta charset="utf-8"><body style="margin:0;background:#fff"><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Arial"><defs><marker id="m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5b6b7a"/></marker></defs>{s}</svg></body></html>')
    out=os.path.abspath(ten); subprocess.run([E,'--headless=new','--disable-gpu','--hide-scrollbars','--force-device-scale-factor=2.5','--user-data-dir='+os.path.join(d,'p'),f'--window-size={W},{H}','--screenshot='+out,'file:///'+f.replace('\\','/')],check=True,timeout=90,capture_output=True)
# Fig. 1
s=''
for x,t in ((20,'1  Inputs per round'),(232,'2  Fixed feature extraction'),(474,'3  Fitted on training folds'),(700,'4  Evaluation')): s+=T(x,24,t,15,700,BLUE)
rows=[(45,['Synthetic clip','first 8 s, 16 kHz'],['WavLM-base (frozen)','mean + SD: 1,536 values'],['Standardize, PCA','128 dimensions']),
(125,['Transcript','from MLAAD'],['MiniLM encoder (frozen)','384 values'],['Standardize, PCA','32 dimensions']),
(205,['Duration and text','length, rate, punctuation'],['5 values'],['Standardize']),
(285,['Earlier rounds','of the same listener'],['Smoothed rates, count','left-out family excluded*'],['Standardize']),
(365,['Synthetic clip','(Test 3 only)'],['UTMOS and','W2V2-AASIST: 2 scores'],['Standardize'])]
for i,(y,a,b,c) in enumerate(rows):
    f='#e8f0fb' if i==0 else '#f6f7f9'; st=BLUE if i==0 else '#9aa5b1'
    s+=B(20,y,178,60,a,f,st)+B(232,y,206,60,b,f,st)+B(474,y,160,60,c,f,st)+A((198,y+30),(230,y+30))+A((438,y+30),(472,y+30))
for y,*_ in rows[1:]: s+=f'<path d="M634 {y+30}H662" stroke="#5b6b7a" stroke-width="1.8"/>'
s+=f'<path d="M662 155V395" stroke="#5b6b7a" stroke-width="1.8"/>'+A((662,275),(698,275))+A((634,75),(698,75))
s+=B(700,45,200,60,['Model with audio','L2 logistic regression'],'#e8f0fb',BLUE)+B(700,245,200,60,['Baseline model','L2 logistic regression'],'#f6f7f9')
s+=A((680,275),(680,95),(698,95))
s+=B(700,145,200,60,['Δ in AUC','ten grouped folds'],'#fdf1ea',OR,2)+A((800,105),(800,143))+A((800,245),(800,207))
s+=T(700,345,'Audio and the baseline inputs',13.5)+T(700,363,'enter the model with audio.',13.5)+T(700,381,'The baseline has no WavLM input.',13.5)
s+=T(20,455,'* Tests 2 and 3. Test 1 uses all earlier rounds and does not include the listener’s earlier accuracy or false-real rate.',13)
xuat('figures/figure_1_overview.png',920,470,s)
# Fig. 3
D=[('Main tests',),('Test 1: generator names',.069,.049,.090),('Test 2: generator families',.0612,.0359,.0886),('Test 3: beyond MOS and detector',.0568,.0308,.0810),('Variants of Test 2',),('No listener history',.106,.071,.149),('No transcript',.062,.036,.091),('Gradient boosting',.036,.014,.061),('32 audio dimensions',.046,.021,.071),('64 audio dimensions',.056,.033,.084),('Simple features, no WavLM',.0057,-.0107,.0221),('Listeners also held out',.058,.033,.086),('First three rounds, retrained',.014,-.029,.062)]
X=lambda v:290+(v+.04)/.2*400
R=34;bot=20+R*len(D);s=''
for t in (0,.05,.1,.15): s+=f'<path d="M{X(t)} 12V{bot}" stroke="{"#555" if t==0 else "#dfe3e8"}" stroke-width="{1.8 if t==0 else 1}"/>'+T(X(t),bot+20,f'{t:.2f}',14,a='middle')
for i,r in enumerate(D):
    y=20+R*i+R/2
    if len(r)==1: s+=T(12,y+5,r[0],16,700);continue
    c=BLUE if i<4 else GR
    s+=T(24,y+5,r[0],15)+f'<path d="M{X(r[2])} {y}H{X(r[3])}M{X(r[2])} {y-5}v10M{X(r[3])} {y-5}v10" stroke="{c}" stroke-width="2.6"/>'
    x=X(r[1]);s+=(f'<circle cx="{x}" cy="{y}" r="6" fill="{c}"/>' if i<4 else f'<rect x="{x-5.5}" y="{y-5.5}" width="11" height="11" fill="{c}"/>')
    s+=T(712,y+5,('%.3f [%.3f, %.3f]'%r[1:]).replace('-','−'),14.5)
s+=T(490,bot+46,'Gain in AUC after adding audio (95% interval)',15,a='middle')
xuat('figures/figure_3_gain.png',890,bot+58,s)
print('ok')
