import pandas as pd,numpy as np,hashlib
from sklearn.model_selection import GroupShuffleSplit
df=pd.read_csv('manifest.csv'); p=pd.read_csv('pairs10.csv')
for base in ['/content/kaggle_mango_leaf_disease/','/content/kaggle_mango_leaf_disease/versions/1/','/root/.cache/kagglehub/datasets/aryashah2k/mango-leaf-disease-dataset/versions/1/']:
    paths=[base+x.split('data/img/')[1] for x in df.path]
    par={a:a for a in paths}
    def find(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb: par[rb]=ra
    d=df.assign(P=paths)
    for _,g in d.groupby('sha256'):
        m=g.P.tolist()
        for q in m[1:]: union(m[0],q)
    nd=p[(~p.exact)&(p.d<=6)].sort_values(['i','j'])
    for a,b in zip(nd.i,nd.j): union(paths[a],paths[b])
    gid=np.array(['group_'+hashlib.sha1(find(x).encode()).hexdigest()[:12] for x in paths])
    a,b=next(GroupShuffleSplit(1,test_size=0.30,random_state=42).split(df,groups=gid))
    va,te=next(GroupShuffleSplit(1,test_size=0.50,random_state=123).split(df.iloc[b],groups=gid[b]))
    sp=np.empty(len(df),dtype=object); sp[a]='train'; sp[b[va]]='validation'; sp[b[te]]='test'
    print(base,len(a),len(va),len(te),df.label[sp=='test'].value_counts().sort_index().tolist())
    if (len(a),len(va),len(te))==(2801,608,591) and df.label[sp=='test'].value_counts().sort_index().tolist()==[79,83,72,83,68,71,69,66]:
        df['grouped']=sp; df['gid']=gid; df.to_csv('manifest_g.csv',index=False); print('MATCH'); break
