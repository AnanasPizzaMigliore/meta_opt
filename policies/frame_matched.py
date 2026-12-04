"""Frame-matched check of the live v5 margin (paper Sec. 6.2): apply OCR repeat to the OCR results of the frames the
cross-check run actually examined (and to its own run), so both rules see the same evidence.
  python policies/frame_matched.py data/real/live2/live2_xcheck_opt.tsv data/real/live2/live2_ocronly.tsv
"""
import sys, collections, random
sys.path.insert(0, 'policies')
import real_eval as re_
from live_eval import tri

def load(path):
    clips = collections.OrderedDict()
    final = {}
    for l in open(path):
        r = l.rstrip('\n').split('\t')
        if r[0] == '#' and len(r) > 6 and r[5] in ('ocr', 'vlm'):
            c = clips.setdefault(r[1], {'ocr': [], 'vlm': {}})
            fi, t = int(r[3]), int(r[4])
            if r[5] == 'ocr':
                c['ocr'].append((fi, t, tri(r[8])))
            else:
                c['vlm'][fi] = (t, tri(r[7]))
        elif r[0].startswith('p') and len(r) >= 4:
            final.setdefault(r[0], {})[r[1]] = (tri(r[2]) if r[2] not in ('ABSTAIN',) else None, int(r[3]))
    return clips, final

def truth(clip):
    p, s = clip.split('_')[:2]
    return None if s == 'c' else tuple(re_.TRUTH[p])

def ocr_repeat(ocr, k=7):
    seen = collections.Counter()
    for fi, t, d in ocr[:k]:
        if d != re_.rp.NONE and d is not None:
            seen[d] += 1
            if seen[d] == 2:
                return d, t
    return None, None

def xcheck(c, k=7):
    # answer at the first examined frame whose VLM date equals that frame's OCR date (VLM result time)
    best = None
    ocrd = {fi: d for fi, t, d in c['ocr'][:k]}
    for fi, (t, v) in c['vlm'].items():
        if fi in ocrd and ocrd[fi] not in (None, re_.rp.NONE) and v == ocrd[fi]:
            if best is None or t < best[1]:
                best = (v, t)
    return best or (None, None)

def score(ans):
    cnt = collections.Counter()
    for clip, (d, t) in ans.items():
        if d is None:
            cnt['abstain'] += 1; continue
        cnt[re_.outcome(d, truth(clip))] += 1
    return cnt

X, XF = load(sys.argv[1]); O, OF = load(sys.argv[2])
clips = [c for c in X if c.split('_')[0] in re_.TRUTH and c.split('_')[0] >= 'p004']
print('clips', len(clips))
fmt = lambda c: f"{c['correct']}/{c['wrong']}/{c['false']}"
xr = {c: xcheck(X[c]) for c in clips}
orx = {c: ocr_repeat(X[c]['ocr']) for c in clips}
oro = {c: ocr_repeat(O[c]['ocr']) for c in clips if c in O}
print('cross-check on its own frames      ', fmt(score(xr)))
print('OCR repeat on cross-check run frames', fmt(score(orx)))
print('OCR repeat on its own run frames    ', fmt(score(oro)))
nx = [len(X[c]['ocr']) for c in clips]; no = [len(O[c]['ocr']) for c in clips if c in O]
print('frames examined: xcheck run mean %.2f, ocr-only run mean %.2f' % (sum(nx)/len(nx), sum(no)/len(no)))
same = sum([f for f, _, _ in X[c]['ocr']] == [f for f, _, _ in O[c]['ocr']] for c in clips if c in O)
print('clips with identical examined frame ids:', same)
# paired difference xcheck - OCR repeat on the same frames, product bootstrap
ok = lambda a, c: a[c][0] is not None and re_.outcome(a[c][0], truth(c)) == 'correct'
byp = collections.defaultdict(lambda: [0, 0])
for c in clips:
    p = c.split('_')[0]; byp[p][0] += ok(xr, c); byp[p][1] += ok(orx, c)
ps = sorted(byp); rnd = random.Random(0); diffs = []
for _ in range(10000):
    s = [rnd.choice(ps) for _ in ps]; diffs.append(sum(byp[p][0] - byp[p][1] for p in s))
diffs.sort(); d0 = sum(byp[p][0] - byp[p][1] for p in ps)
print('same-frame difference xcheck - OCR repeat: %+d (95%% CI [%d, %d])' % (d0, diffs[250], diffs[9749]))
# correct before the 12 s clip ends (logged decisions)
for name, F, rule in (('xcheck', XF, 'xcheck'), ('ocr2', OF, 'ocr2')):
    n = sum(1 for c in clips if rule in F.get(c, {}) and F[c][rule][0] is not None and F[c][rule][1] <= 12000 and re_.outcome(F[c][rule][0], truth(c)) == 'correct')
    print(f'{name}: correct by 12 s = {n}')
# same-frame correct by deadline
for L in (5, 10, 12, 20, 999):
    a = sum(1 for c in clips if xr[c][0] is not None and xr[c][1] <= L*1000 and re_.outcome(xr[c][0], truth(c)) == 'correct')
    b = sum(1 for c in clips if orx[c][0] is not None and orx[c][1] <= L*1000 and re_.outcome(orx[c][0], truth(c)) == 'correct')
    print(f'same frames, by {L}s: xcheck {a}  OCR repeat {b}')
