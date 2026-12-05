import sys, struct, os, shutil, numpy as np
src, dst = sys.argv[1], sys.argv[2]
shutil.copytree(src, dst, dirs_exist_ok=True)
for root, _, files in os.walk(dst):
    for f in files:
        if not f.endswith(".cmf"): continue
        p = os.path.join(root, f); d = bytearray(open(p, "rb").read())
        nt, nv = struct.unpack("<ii", d[:8])
        idx = np.frombuffer(bytes(d[8:8+nt*12]), dtype=np.int32).reshape(-1, 3).copy()
        idx[:, [1, 2]] = idx[:, [2, 1]]
        d[8:8+nt*12] = idx.tobytes()
        open(p, "wb").write(d)
print("flipped", dst)
