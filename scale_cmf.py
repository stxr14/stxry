import sys, struct, os, shutil, numpy as np
src, dst, k = sys.argv[1], sys.argv[2], float(sys.argv[3])
shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
for root, _, files in os.walk(dst):
    for f in files:
        if not f.endswith(".cmf"): continue
        p = os.path.join(root, f); d = bytearray(open(p, "rb").read())
        nt, nv = struct.unpack("<ii", d[:8]); off = 8 + nt*12
        v = np.frombuffer(bytes(d[off:off+nv*12]), dtype=np.float32).reshape(-1, 3) * np.float32(k)
        d[off:off+nv*12] = v.astype(np.float32).tobytes(); open(p, "wb").write(d)
print("scaled by", k)
