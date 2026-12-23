import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedGroupKFold
df=pd.read_csv('manifest_g.csv'); leaf=pd.read_csv('strictm.csv').leaf
f=np.zeros(4000,int)
for k,(_,ix) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(df,df.label,groups=leaf)): f[ix]=k
out=pd.DataFrame({'leaf':leaf})
for k in range(5):
    out[f'fold{k}']=np.where(f==k,'test',np.where(f==(k+1)%5,'validation','train'))
    s=out[f'fold{k}']
    assert df.assign(l=leaf,s=s).groupby('l').s.nunique().max()==1
    print(k,s.value_counts().to_dict(),df.label[s=='test'].value_counts().sort_index().tolist())
out.to_csv('folds.csv',index=False)
