"""Build the controlled-series manifest from the local copy of the robot logs (catalog_all.csv from catalog.py).
   python -m analysis.basler.build_manifest   -> manifest.csv (series_id, kind, scene, file, var, exp_us, z_tcp, ...)
Series:
  zsweep  : the dlook Z sweep (k00..k04, same TCP XY/orientation, camera lowered in 5 equal steps, fixed lens,
            exposure 3000 us, gain 0 dB); var = camera descent dz = z(k00) - z (mm)
  exposure: frames of the same pose at different exposure times (gain 0 dB). Sources: the find-stage ladder
            (bv2_find.ppm + bv2_find_e3600..e6200) and each look's ladder (exp_kNN[r|v]_e<us>.ppm + kNN.ppm);
            same pose is CHECKED by gradient-image NCC >= 0.9 of 128 px thumbnails (the ladder file names alone do
            not say whether the look's regrab moved). var = exposure (us).
"""
import json, os, re
import numpy as np, pandas as pd
from PIL import Image
from physiqa.paths import DATA_ROOT  # noqa: E402

H = os.path.join(DATA_ROOT, "basler_frames")
OUT = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(OUT, "catalog_all.csv"))
d["path"] = d.path.str.replace(chr(92), "/", regex=False)
d["file"] = H + "/" + d.path.str[:-4] + ".png"
d["fn"] = d.path.str.split("/").str[-1]; d["dir"] = d.path.str.rsplit("/", n=1).str[0]
d["tcpv"] = d.tcp.apply(lambda t: None if pd.isna(t) or t == "null" else json.loads(t))
rows = []
# ---- Z sweeps
z = d[d.why.fillna("").str.contains("Z sweep") & d.fn.str.match(r"^k\d+\.ppm$")]
for dr, s in z.groupby("dir"):
    s = s.sort_values("fn")
    if len(s) != 5:
        continue
    t = np.array(list(s.tcpv))
    if np.ptp(t[:, 0]) > 3 or np.ptp(t[:, 1]) > 3 or np.ptp(np.cos(np.radians(t[:, 3]))) > 0.01:
        continue
    scene = f"xy{round(t[0, 0] / 10) * 10}_{round(t[0, 1] / 10) * 10}_z{round(t[0, 2] / 10) * 10}"
    for (_, r), tt in zip(s.iterrows(), t):
        rows.append(dict(series_id="Z_" + dr.split("/")[0] + ("_a2" if "attempt_2" in dr else ""), kind="zsweep", scene=scene,
                         file=r.file, var=round(t[0, 2] - tt[2], 1), z_tcp=tt[2], exp_us=r.exp, step=int(r.fn[1:3])))


# ---- exposure series
def thumb(p):
    g = np.asarray(Image.open(p).convert("L").resize((128, 107), Image.BILINEAR), np.float32)
    gx = np.diff(g, axis=1)[:-1]; gy = np.diff(g, axis=0)[:, :-1]; e = np.hypot(gx, gy).ravel()
    return (e - e.mean()) / (e.std() + 1e-6)


cand = []
fz = d[d.fn.str.match(r"^bv\d_find(_e\d+)?\.ppm$") & ~d.path.str.contains("tankbase|find_survey")]
for dr, s in fz.groupby("dir"):
    if s.exp.nunique() > 1:
        cand.append(("F_" + dr.split("/")[0], s))
lk = d[d.fn.str.match(r"^(exp_)?k\d+[rv]?(_e\d+)?\.ppm$")].copy()
lk["kn"] = lk.fn.str.extract(r"(k\d+)")[0]
for (dr, kn), s in lk.groupby(["dir", "kn"]):
    if s.exp.nunique() > 1:
        cand.append((f"E_{dr.split('/')[0]}{'_a2' if 'attempt_2' in dr else ''}_{kn}", s))
nccs = []; rej = 0
for sid, s in cand:
    s = s.reset_index(drop=True); T = [thumb(f) for f in s.file]
    # clusters: greedy, anchored on each 3000 us frame (the ladder starts there)
    used = set(); ci = 0
    for a_ in [i for i in range(len(s)) if s.exp[i] == 3000] + list(range(len(s))):
        if a_ in used:
            continue
        mem = [a_] + [b for b in range(len(s)) if b != a_ and b not in used and float(np.mean(T[a_] * T[b])) >= 0.9]
        for b in mem[1:]:
            nccs.append(float(np.mean(T[a_] * T[b])))
        rej += sum(1 for b in range(len(s)) if b not in used and b not in mem and s.exp[b] != s.exp[a_]) if s.exp[a_] == 3000 else 0
        used |= set(mem); g = s.loc[mem].drop_duplicates("exp")
        if g.exp.nunique() >= 2:
            for _, r in g.iterrows():
                rows.append(dict(series_id=f"{sid}_c{ci}", kind="exposure", scene=sid, file=r.file, var=float(r.exp), exp_us=r.exp,
                                 z_tcp=r.tcpv[2] if r.tcpv else np.nan))
            ci += 1
man = pd.DataFrame(rows); man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
for k, g in man.groupby("kind"):
    n = g.groupby("series_id").size()
    print(k, "series", len(n), "frames", len(g), "levels per series", n.value_counts().to_dict(), "scenes", g.scene.nunique())
ex = man[man.kind == "exposure"]
print("exposure level sets", ex.groupby("series_id")["var"].apply(lambda v: tuple(sorted(v))).value_counts().to_dict())
print("NCC of accepted members: min", round(min(nccs), 3) if nccs else None)
print("candidate groups", len(cand), "non-matching frames seen from a 3000 us anchor", rej)
