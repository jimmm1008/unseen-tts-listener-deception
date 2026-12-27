"""Fig. 2, kho ngang: du lieu va hai cach chia. Run from the repository root. O vuong chi minh hoa."""
src = open('code/figures/figures_1_and_3.py', encoding='utf8').read(); exec(src[:src.index('# Fig. 1\n')])
TR, TE = '#2f73c9', '#e8713a'
s = T(20, 24, '(a) Data', 16, 700, BLUE)
for x, w, l in ((20, 230, ['35,532 rounds', 'listening game']), (300, 270, ['19,305 rounds, 100 generators', 'synthetic clips, first listen only']), (620, 280, ['15,259 rounds, 99 generators', '12,416 clips, 1,735 listeners'])):
    s += B(x, 38, w, 62, l, '#f6f7f9')
s += A((250, 69), (298, 69)) + A((570, 69), (618, 69))
s += T(20, 138, '(b) Two ways to split the generators into ten folds', 16, 700, BLUE)
s += f'<rect x="630" y="125" width="26" height="16" fill="{TR}"/>' + T(664, 138, 'training', 14.5) + f'<rect x="752" y="125" width="26" height="16" fill="{TE}"/><path d="M752 141l16 -16M762 141l16 -16" stroke="#7a2f0c" stroke-width="1.5"/>' + T(786, 138, 'test', 14.5)
for x0, ten, o, d in ((20, 'By generator name (Test 1)', {(0, 3), (1, 1), (2, 4)}, 'Relatives may stay in training (72% of test rounds)'), (470, 'By family (Tests 2 and 3)', {(1, j) for j in range(5)}, 'No generator from the same assigned family in training')):
    s += f'<rect x="{x0}" y="154" width="430" height="196" rx="5" fill="#fff" stroke="#9aa5b1" stroke-width="1.5"/>' + T(x0+215, 180, ten, 16, 700, a='middle')
    for i in range(3):
        y = 194 + i*40; s += T(x0+16, y+21, 'Family ' + 'ABC'[i], 14.5)
        for j in range(5):
            x = x0 + 92 + j*65; te = (i, j) in o
            s += f'<rect x="{x}" y="{y}" width="58" height="31" fill="{TE if te else TR}"/>'
            if te: s += ''.join(f'<path d="M{x+k} {y+31}l31 -31" stroke="#7a2f0c" stroke-width="1.5"/>' for k in (0, 9, 18, 27))
    s += T(x0+215, 335, d, 14.5, a='middle')
xuat('figures/figure_2_design.png', 920, 362, s)
