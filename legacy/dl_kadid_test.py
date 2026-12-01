"""Fetch the KADID-10k test-split images listed in need_test.txt from OSF, with backoff on HTTP 429 (helper for set B)."""
import os
import time
import urllib.request
from physiqa.paths import DATA_ROOT  # noqa: E402

D = os.path.join(DATA_ROOT, "kadid10k/images")
todo = [l.split() for l in open(os.path.join(DATA_ROOT, "kadid10k/need_test.txt"))]
ok = lambda p: os.path.exists(p) and open(p, "rb").read(8).startswith(b"\x89PNG")  # noqa: E731
todo = [(u, n) for u, n in todo if not ok(os.path.join(D, n))]
print("todo", len(todo), flush=True)
wait = 1.0
for i, (u, n) in enumerate(todo):
    for attempt in range(8):
        try:
            data = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=60).read()
            if data[:8] == b"\x89PNG\r\n\x1a\n":
                open(os.path.join(D, n), "wb").write(data); wait = max(0.5, wait * 0.9); break
        except Exception as e:  # 429 or network
            pass
        wait = min(60, wait * 2); time.sleep(wait)
    else:
        print("FAIL", n, flush=True)
    time.sleep(wait)
    if i % 100 == 0:
        print(i, len(todo), round(wait, 2), flush=True)
print("done", sum(ok(os.path.join(D, n)) for _, n in (l.split() for l in open(os.path.join(DATA_ROOT, "kadid10k/need_test.txt")))), flush=True)
