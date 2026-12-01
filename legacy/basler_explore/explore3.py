import pandas as pd, json
d=pd.read_pickle('cat.pkl')
z=d[d.why.fillna('').str.contains('Z sweep')]
for dr,s in z.groupby('dir'):
    s=s.sort_values('fn')
    t=[json.loads(x) for x in s.tcp]
    print(dr, len(s), ' '.join(f"{f}:({a[0]:.0f},{a[1]:.0f},{a[2]:.0f},{a[3]:.0f},{a[4]:.0f})" for f,a in zip(s.fn,t)))
