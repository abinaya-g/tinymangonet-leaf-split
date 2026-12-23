import os, hashlib, pathlib, itertools, json
import numpy as np, pandas as pd, imagehash
from PIL import Image
from sklearn.model_selection import train_test_split, GroupShuffleSplit
root=pathlib.Path('data/img')
rows=[]
for d in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p:p.name):
    for p in sorted(d.rglob('*'), key=lambda p:p.as_posix()):
        if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
            rows.append((p.as_posix(), d.name, p.name))
df=pd.DataFrame(rows,columns=['path','label','name'])
classes=sorted(df.label.unique()); df['label_id']=df.label.map({c:i for i,c in enumerate(classes)})
df['sha256']=[hashlib.sha256(open(p,'rb').read()).hexdigest() for p in df.path]
H=[imagehash.phash(Image.open(p).convert('RGB')) for p in df.path]
B=np.array([h.hash.flatten() for h in H],dtype=np.uint8)
D=(B[:,None,:]!=B[None,:,:]).sum(2) if False else None
Bf=B.astype(np.int16); s=Bf.sum(1); D=(s[:,None]+s[None,:]-2*(Bf@Bf.T)).astype(np.int16)
df['phash']=[str(h) for h in H]
# primary split
gt=df.groupby('sha256').agg(label=('label','first')).reset_index()
tr,tmp=train_test_split(gt,test_size=0.30,random_state=42,stratify=gt.label)
va,te=train_test_split(tmp,test_size=0.50,random_state=42,stratify=tmp.label)
sp=np.where(df.sha256.isin(tr.sha256),'train',np.where(df.sha256.isin(va.sha256),'validation','test'))
df['primary']=sp
print(df.primary.value_counts().to_dict()); print(pd.crosstab(df.label,df.primary))
sha=df.sha256.values
I,J=np.where(np.triu(D<=10,1))
pairs=pd.DataFrame({'i':I,'j':J,'d':D[I,J],'exact':sha[I]==sha[J]})
nd=pairs[(~pairs.exact)&(pairs.d<=6)]
print('near pairs',len(nd), nd.d.value_counts().sort_index().to_dict())
lab=df.label.values
print('mixed label pairs',int((lab[nd.i]!=lab[nd.j]).sum()))
par=list(range(len(df)))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
def u(a,b):
    ra,rb=f(a),f(b)
    if ra!=rb: par[rb]=ra
for _,g in df.groupby('sha256'):
    m=list(g.index)
    for k in m[1:]: u(m[0],k)
for a,b in zip(nd.i,nd.j): u(a,b)
df['comp']=[f(k) for k in range(len(df))]
g=df.groupby('comp'); print('groups',df.comp.nunique(),'max',g.size().max(),'mixed',int((g.label.nunique()>1).sum()))
g1a,g1=next(GroupShuffleSplit(1,test_size=0.30,random_state=42).split(df,groups=df.comp))
# original code uses sha1 group ids; GroupShuffleSplit orders groups by sorted id
gid=np.array(['group_'+hashlib.sha1(('/content/x'+str(c)).encode()).hexdigest()[:12] for c in df.comp])
df.to_csv('manifest.csv',index=False); pairs.to_csv('pairs10.csv',index=False)
test=np.where(sp=='test')[0]; trn=np.where(sp=='train')[0]
for t in [0,2,4,6,8,10]:
    m=(D[np.ix_(test,trn)]<=t).any(1); print('test with train match d<=',t,int(m.sum()))
comps=df.comp.values
m=np.isin(comps[test],comps[trn]); print('test sharing component with train',int(m.sum()))
