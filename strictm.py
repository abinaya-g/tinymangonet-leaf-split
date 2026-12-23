import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedGroupKFold
df=pd.read_csv('manifest_g.csv'); o=pd.read_csv('orbm.csv'); p=pd.read_csv('pairs10.csv')
def comps(T):
    par=list(range(4000))
    def f(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    def u(a,b):
        ra,rb=f(a),f(b)
        if ra!=rb: par[rb]=ra
    for _,g in df.groupby('sha256'):
        m=list(g.index)
        for k in m[1:]: u(m[0],k)
    q=p[(~p.exact)&(p.d<=2)]
    for a,b in zip(q.i,q.j): u(a,b)
    s=o[o.inliers>=T]
    for a,b in zip(s.i,s.j): u(a,b)
    return np.array([f(k) for k in range(4000)])
for T in [30,40,60]:
    c=comps(T); g=df.groupby(c); sz=g.size()
    print(T,'groups',len(sz),'max',sz.max(),'mixed',int((g.label.nunique()>1).sum()),sz.value_counts().sort_index().head(12).to_dict(), sz.sort_values().tail(8).tolist())
c=comps(30); sp=df.primary.values
test=sp=='test'; trc=set(c[sp=='train'])
print('test with leaf-group member in train',sum(c[i] in trc for i in np.where(test)[0]))
# direct matches
direct=set()
L=pd.concat([o[o.inliers>=30][['i','j']],p[(~p.exact)&(p.d<=2)][['i','j']]])
for a,b in zip(L.i,L.j):
    if sp[a]=='test' and sp[b]=='train': direct.add(a)
    if sp[b]=='test' and sp[a]=='train': direct.add(b)
print('direct',len(direct))
d=df.assign(lg=c)
print(pd.crosstab(df.label[list(direct)],'n'))
print(d.groupby('label').lg.nunique())
# stratified group split ~70/15/15
folds=np.zeros(4000,int)
for k,(_,ix) in enumerate(StratifiedGroupKFold(20,shuffle=True,random_state=42).split(df,df.label,groups=c)): folds[ix]=k
df['strict']=np.where(folds<14,'train',np.where(folds<17,'validation','test'))
print(df.strict.value_counts()); print(pd.crosstab(df.label,df.strict))
g=df.assign(c=c).groupby('c').strict.nunique(); assert g.max()==1
s=df.strict.values; print('residual direct',sum(1 for a,b in zip(L.i,L.j) if s[a]!=s[b]))
for name in ['primary','grouped','strict']:
    s=df[name].values; te=set()
    for a,b in zip(L.i,L.j):
        if s[a]=='test' and s[b]=='train': te.add(a)
        if s[b]=='test' and s[a]=='train': te.add(b)
    print(name,'test with verified same-leaf match in train',len(te),(s=='test').sum())
df[['strict']].assign(leaf=c).to_csv('strictm.csv',index=False)
