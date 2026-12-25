import numpy as np, itertools, scipy.sparse as sp
from scipy.optimize import linprog
def best_pairwise(n,G):
    g=np.linspace(0,1,G); pts=np.array(list(itertools.product(range(G),repeat=n)))
    pairs=list(itertools.combinations(range(n),2)); nv=len(pairs)*G*G+1
    P=len(pts); tgt=np.prod(g[pts],axis=1)
    rows=[];cols=[];vals=[]
    for pi,(a,b) in enumerate(pairs):
        idx=pi*G*G+pts[:,a]*G+pts[:,b]
        rows+= [np.arange(P), P+np.arange(P)]; cols+=[idx,idx]; vals+=[np.ones(P),-np.ones(P)]
    rows+=[np.arange(2*P)]; cols+=[np.full(2*P,nv-1)]; vals+=[-np.ones(2*P)]
    A=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(2*P,nv))
    b=np.r_[tgt,-tgt]; c=np.zeros(nv); c[-1]=1
    r=linprog(c,A_ub=A,b_ub=b,bounds=[(None,None)]*(nv-1)+[(0,None)],method='highs'); return r.fun
for n,G in [(3,5),(3,9),(3,21),(4,5),(4,9),(4,13),(5,5),(5,7),(5,9),(6,5),(6,6),(7,4),(7,5)]:
    print(n,G,round(best_pairwise(n,G),5),flush=True)
