import sys, struct, os, glob, numpy as np
for p in sorted(glob.glob(sys.argv[1]+"/*.cmf"), key=lambda x:int(x.split("_")[-1].split(".")[0])):
    d=open(p,"rb").read(); nt,nv=struct.unpack("<ii",d[:8])
    idx=np.frombuffer(d[8:8+nt*12],dtype=np.int32).reshape(-1,3); v=np.frombuffer(d[8+nt*12:],dtype=np.float32).reshape(-1,3)
    print(os.path.basename(p),"tris",nt,"verts",nv,"idxmax",idx.max(),"min",np.round(v.min(0)),"max",np.round(v.max(0)))
