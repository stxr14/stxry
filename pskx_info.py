import sys, struct, glob, os
import numpy as np
def read(path):
    d=open(path,'rb').read(); o=0; chunks={}
    while o+32<=len(d):
        cid=d[o:o+20].split(b'\0')[0].decode(); typ,size,cnt=struct.unpack('<iii',d[o+20:o+32]); o+=32
        chunks[cid]=(size,cnt,d[o:o+size*cnt]); o+=size*cnt
    return chunks
for path in sys.argv[1:]:
    c=read(path)
    pts=np.frombuffer(c['PNTS0000'][2],dtype=np.float32).reshape(-1,3)
    fk=[k for k in c if k.startswith('FACE')][0]
    print(os.path.basename(path), "verts",len(pts),"faces",c[fk][1],"min",np.round(pts.min(0)),"max",np.round(pts.max(0)))
