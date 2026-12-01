"""Copy every .ppm frame (as lossless .png) + its .json from the robot logs to a local folder.
   python -m analysis.basler.copy_frames <raw_capture_dir> <datasets>/basler_frames"""
import glob, os, shutil, sys
from PIL import Image
root, out = sys.argv[1], sys.argv[2]
ps = sorted(glob.glob(os.path.join(root, "**", "*.ppm"), recursive=True))
for i, p in enumerate(ps):
    rel = os.path.relpath(p, root); dst = os.path.join(out, os.path.splitext(rel)[0] + ".png")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        Image.open(p).convert("RGB").save(dst, compress_level=1)
    j = os.path.splitext(p)[0] + ".json"
    if os.path.exists(j) and not os.path.exists(os.path.splitext(dst)[0] + ".json"):
        shutil.copy2(j, os.path.splitext(dst)[0] + ".json")
    if i % 100 == 0: print(i, len(ps), flush=True)
# also the frame_service metadata + logs of each look (small)
for j in glob.glob(os.path.join(root, "*", "**", "frame_service", "*.json"), recursive=True):
    dst = os.path.join(out, os.path.relpath(j, root)); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst): shutil.copy2(j, dst)
print("done")
