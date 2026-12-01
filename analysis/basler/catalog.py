"""Catalog every .ppm in the robot logs with tcp / exposure / gain from its sidecar json."""
import glob, json, os, sys, csv
root = sys.argv[1]; out = sys.argv[2]
rows = []
for p in glob.glob(os.path.join(root, "**", "*.ppm"), recursive=True):
    j = os.path.splitext(p)[0] + ".json"
    r = dict(path=os.path.relpath(p, root), run=os.path.relpath(p, root).split(os.sep)[0], has_json=os.path.exists(j))
    if r["has_json"]:
        try:
            m = json.load(open(j, encoding="utf-8"))
            t = m.get("tcp")
            try: t = [float(v) for v in t]
            except Exception: t = None
            fs = m.get("frameService", {}) or {}
            r.update(tcp=json.dumps(t), exp=(fs.get("exposure_us") or {}).get("actual", m.get("exposure_us")),
                     gain=(fs.get("gain") or {}).get("actual"), why=(m.get("exposure") or {}).get("why", "")[:80] if isinstance(m.get("exposure"), dict) else "",
                     keys=",".join(sorted(m.keys()))[:200], w=m.get("widthPx"), h=m.get("heightPx"))
        except Exception as e:
            r["err"] = str(e)
    rows.append(r)
keys = sorted({k for r in rows for k in r})
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
print(len(rows))
