import pickle, numpy as np, sys
for nm in sys.argv[1:]:
    st=pickle.load(open(f'out/real_stoch_{nm}.pkl','rb'))
    det=np.array(st['kb'][(None,0)]); Qs=sorted(q for q in set(k[0] for k in st['kb']) if q)
    M=np.array([(det-np.array([st['kb'][k] for k in st['kb'] if k[0]==Q])).mean(0) for Q in Qs])
    print(nm,'Q',Qs); print(' first-cluster shifts',np.round(M[:,0],4))
    print(' slope first',round(np.polyfit(np.log(Qs),np.log(M[:,0]),1)[0],3),' slope of min over clusters',round(np.polyfit(np.log(Qs),np.log(M.min(1)),1)[0],3),
          ' slope mean over clusters',round(np.polyfit(np.log(Qs),np.log(M.mean(1)),1)[0],3))
