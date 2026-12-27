"""Hinh RQ3: ti le "real" cua nguoi nghe va may do goc, 54 cong cu tu 100 luot, tinh lai tu data.csv. Run from the repository root."""
import csv, collections
src = open('code/figures/figures_1_and_3.py', encoding='utf8').read(); exec(src[:src.index('# Fig. 1\n')])
r = [x for x in csv.DictReader(open('data/data.csv', encoding='utf8')) if x['true_label'] == 'fake' and not x['attack_id'].lower().startswith(('asvspoof5', 'dev01')) and x['attack_id'] != 'InTheWild']
r.sort(key=lambda x: (x['uid'], int(x['rounds_played']))); seen = set(); c = collections.defaultdict(list)
for x in r:
    k = (x['uid'], x['attack_id'], x['filename'])
    if k not in seen: seen.add(k); c[x['attack_id']].append((x['user_decision'] == 'real', x['ml_decision'] == 'real'))
D = [(sum(b for _, b in v)/len(v), sum(a for a, _ in v)/len(v), len(v)) for v in c.values() if len(v) >= 100]
assert len(seen) == 19305 and len(D) == 54 and sum(d[0] == 0 for d in D) == 20
W, H = 640, 300; X = lambda v: 80 + v/.9*W; Y = lambda v: 20 + H - v/.55*H; s = ''
for t in range(0, 10): s += f'<path d="M{X(t/10)} {Y(0)}V{Y(.55)}" stroke="#e3e7ec"/>' + T(X(t/10), Y(0)+22, f'{t/10:.1f}', 16, a='middle')
for t in range(0, 6): s += f'<path d="M{X(0)} {Y(t/10)}H{X(.9)}" stroke="#e3e7ec"/>' + T(70, Y(t/10)+6, f'{t/10:.1f}', 16, a='end')
for a, b, n in D: s += f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{(n/12)**.5+2:.1f}" fill="{BLUE}" fill-opacity=".65" stroke="#fff"/>'
s += T(X(.45), Y(0)+50, 'False-real rate of the original detector', 17, a='middle')
s += f'<text transform="translate(26 {20+H/2}) rotate(-90)" font-size="17" fill="{INK}" text-anchor="middle">False-real rate of listeners</text>'
xuat('figures/figure_5_rq3.png', 740, 382, s); print(min(d[2] for d in D), max(d[2] for d in D))
