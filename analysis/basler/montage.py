import sys, pandas as pd
from PIL import Image
man = pd.read_csv("manifest.csv"); sid = sys.argv[1]; out = sys.argv[2]
g = man[man.series_id == sid].sort_values("var")
ims = [Image.open(f) for f in g.file]
W = Image.new("RGB", (300 * len(ims), 250 + 200))
for i, im in enumerate(ims):
    W.paste(im.resize((300, 250)), (300 * i, 0))
    w, h = im.size; W.paste(im.crop((w//2-100, h//2-100, w//2+100, h//2+100)).resize((200, 200)), (300 * i + 50, 250))
W.save(out); print(list(g["var"]))
