import os, sys, pickle
import exp_final as E
SEL=pickle.load(open('out/selected.pkl','rb'))
for c in ('FT','MP','MPC','AIF'):
    if c in SEL: E.TUNED[c]=SEL[c]
print('TUNED',E.TUNED,flush=True)
job=sys.argv[1]; ctrls=sys.argv[2].split(',') if len(sys.argv)>2 and sys.argv[2] else None; tag=sys.argv[3] if len(sys.argv)>3 else ''
if job in ('F1','F2','F3'): getattr(E,job)(ctrls,tag)
else: getattr(E,job)(tag)
