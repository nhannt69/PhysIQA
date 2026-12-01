"""Download KADID-10k images from the OSF mirror (node xkqjh), with md5 verification and parallel threads.

    python scripts/download_kadid.py [n_threads] [regex on file names]
Images go to $PHYSIQA_KADID_ROOT/images (default <repo>/datasets/kadid10k/images). dmos.csv is part of the official
KADID-10k release and must be placed in $PHYSIQA_KADID_ROOT.
"""
import hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiqa.data import KADID_ROOT  # noqa: E402

ROOT = KADID_ROOT
OUT = os.path.join(ROOT, "images")
LIST_URL = "https://api.osf.io/v2/nodes/xkqjh/files/osfstorage/5eaff60d69d3e100d4de9f2b/?page[size]=100"
MANIFEST = os.path.join(ROOT, "osf_manifest.json")
UA = {"User-Agent": "physiqa-downloader/1.0"}

def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def listing():
    if os.path.exists(MANIFEST):
        return json.load(open(MANIFEST))
    items, url = [], LIST_URL
    while url:
        for k in range(5):
            try:
                d = json.loads(get(url)); break
            except Exception as e:
                time.sleep(3 * (k + 1))
        else:
            raise RuntimeError("listing failed " + url)
        for f in d["data"]:
            a = f["attributes"]
            items.append({"name": a["name"], "size": a["size"], "md5": a["extra"]["hashes"]["md5"],
                          "url": f["links"]["download"]})
        url = d["links"].get("next")
        print("listed", len(items), flush=True)
    json.dump(items, open(MANIFEST, "w"))
    return items

def md5(b):
    return hashlib.md5(b).hexdigest()

def fetch(it):
    p = os.path.join(OUT, it["name"])
    if os.path.exists(p) and os.path.getsize(p) == it["size"]:
        return "skip"
    for k in range(6):
        try:
            b = get(it["url"], timeout=120)
            if md5(b) != it["md5"]:
                raise ValueError("md5 mismatch")
            with open(p + ".part", "wb") as f:
                f.write(b)
            os.replace(p + ".part", p)
            return "ok"
        except Exception as e:
            time.sleep(2 * (k + 1))
    return "fail:" + it["name"]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = listing()
    print("total files in OSF images folder:", len(items), flush=True)
    nthreads = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    if len(sys.argv) > 2:  # optional regex filter on file names, e.g. "^I\d\d\.png$" for references only
        import re
        items = [it for it in items if re.search(sys.argv[2], it["name"])]
        print("filtered to", len(items), flush=True)
    fails, done = [], 0
    with ThreadPoolExecutor(nthreads) as ex:
        futs = [ex.submit(fetch, it) for it in items]
        for fu in as_completed(futs):
            r = fu.result(); done += 1
            if r.startswith("fail"):
                fails.append(r)
            if done % 50 == 0:
                print(done, "done,", len(fails), "fails", flush=True)
    print("FINISHED", done, "fails:", fails, flush=True)
