import pandas as pd, re, json, numpy as np
d=pd.read_csv('catalog_all.csv')
d['path']=d.path.str.replace(chr(92),'/',regex=False)
d['fn']=d.path.str.split('/').str[-1]
d['dir']=d.path.str.rsplit('/',n=1).str[0]
d['k']=d.fn.str.extract(r'^(?:exp_|pre_|vpre_|cpre_)?(k\d+[rv]?)')[0]
g=d[d.k.notna()].groupby(['dir','k']).exp.agg(lambda s: tuple(sorted(set(s))))
print(g.value_counts().head(20))
d['tk']=d.tcp.apply(lambda t: None if pd.isna(t) or t=='null' else tuple(round(v) for v in json.loads(t)))
g2=d[d.tk.notna()].groupby(['run','tk']).exp.agg(lambda s: tuple(sorted(set(s))))
print(g2[g2.apply(len)>1].value_counts())
print(d.tk.isna().sum())
d.to_pickle('cat.pkl')
