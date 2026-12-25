import pickle, numpy as np, os, ast
SEL={}
for c in ['FT','MP','MPC','AIF','MARL']:
    f=f'out/tune2_{c}.pkl' if c in ('MPC','AIF','MARL') else 'out/tune2_FT_MP.pkl'
    if not os.path.exists(f): continue
    T={k:v for k,v in pickle.load(open(f,'rb')).items() if k[0]==c}
    for suf in ('x','y'):
        if os.path.exists(f'out/tune2_{c}{suf}.pkl'): T.update({k:v for k,v in pickle.load(open(f'out/tune2_{c}{suf}.pkl','rb')).items() if k[0]==c})
    ok={k:v for k,v in T.items() if all(v[3])}
    pool=ok if ok else T
    best=max(np.mean(v[0]) for v in pool.values())
    cand={k:v for k,v in pool.items() if np.mean(v[0])>=best-0.005}
    k=min(cand,key=lambda k:np.mean(cand[k][1]))
    SEL[c]=ast.literal_eval(k[1]) if c!='MARL' else k[1]
    print(c,'->',k[1],'lam_b %.3f delay %.0f rec %d/4'%(np.mean(T[k][0]),np.mean(T[k][1]),sum(T[k][3])), '| feasible:',len(ok),'/',len(T))
pickle.dump(SEL,open('out/selected.pkl','wb'))
