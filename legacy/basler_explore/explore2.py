import pandas as pd
d=pd.read_pickle('cat.pkl')
g2=d[d.tk.notna()].groupby(['run','tk'])
for key,s in g2:
    if len(set(s.exp))>=3:
        print(key); print(s[['path','exp','why']].to_string())
g=d[d.k.notna()].groupby(['dir','k'])
for key,s in g:
    if len(set(s.exp))>=3: print(key); print(s[['fn','exp','tcp']].to_string())
# pair sample
s=g.get_group(list(k for k,s in g if len(set(s.exp))==2)[0]); print(s[['fn','exp','tcp','why']].to_string())
