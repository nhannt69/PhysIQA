import pandas as pd, re
d=pd.read_pickle('cat.pkl')
d=d[d.k.notna() & ~d.fn.str.match(r'^(pre|vpre|cpre)_')]
d['kn']=d.fn.str.extract(r'(k\d+)')[0]
c=0
for (dr,kn),s in d.groupby(['dir','kn']):
    if s.fn.str.contains('r_e|v_e').any() and c<6:
        print(dr,kn, list(zip(s.fn,s.exp))); c+=1
print(d.groupby(['dir','kn']).size().value_counts())
