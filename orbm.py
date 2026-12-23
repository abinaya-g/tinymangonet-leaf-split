import cv2,numpy as np,pandas as pd,sys,time
from mask import leafmask
from multiprocessing import Pool
def init():
    global F,df
    cv2.setNumThreads(1)
    df=pd.read_csv('manifest.csv'); F=[]
    orb=cv2.ORB_create(nfeatures=600,fastThreshold=10)
    for p in df.path:
        c=cv2.imread(p); s=320/max(c.shape[:2]); c=cv2.resize(c,None,fx=s,fy=s); g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY)
        k,d=orb.detectAndCompute(g,leafmask(c))
        F.append((np.float32([x.pt for x in k]),d))
def one(i):
    bf=cv2.BFMatcher(cv2.NORM_HAMMING); out=[]
    cv2.setRNGSeed(int(i))
    pi,di=F[i]
    if di is None: return out
    for j in np.where((df.label.values==df.label.values[i])&(np.arange(len(df))>i))[0]:
        pj,dj=F[j]
        if dj is None or len(dj)<2: continue
        m=[a for a,b in (x for x in bf.knnMatch(di,dj,k=2) if len(x)==2) if a.distance<0.75*b.distance]
        if len(m)<15: continue
        src=pi[[a.queryIdx for a in m]]; dst=pj[[a.trainIdx for a in m]]
        M,inl=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=4)
        if M is None: continue
        n=int(inl.sum())
        if n>=12:
            sc=float(np.hypot(M[0,0],M[1,0]))
            out.append((i,int(j),len(m),n,n/len(m),sc))
    return out
if __name__=='__main__':
    t=time.time()
    with Pool(max(1,__import__('os').cpu_count()-1),initializer=init) as P:
        R=[r for o in P.map(one,range(4000),chunksize=8) for r in o]
    pd.DataFrame(R,columns=['i','j','matches','inliers','ratio','scale']).to_csv('orbm.csv',index=False)
    print(len(R),time.time()-t)
