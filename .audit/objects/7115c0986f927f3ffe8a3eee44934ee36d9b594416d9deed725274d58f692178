#!/usr/bin/env python3
"""Stream the first N compressed bytes (default 260 MB) of the official LJSpeech-1.1.tar.bz2 and extract what is complete.
Only a subset (~1.2k clips, ~350 MB on disk) is ever written; the 2.6 GB archive is never stored.
Output: ./lj/LJSpeech-1.1/{metadata.csv,wavs/}   (set LJSPEECH_DIR to point the code at it).
LJ Speech is in the public domain: https://keithito.com/LJ-Speech-Dataset/"""
import bz2, tarfile, urllib.request, sys, os
URL="https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
LIMIT=int(sys.argv[1]) if len(sys.argv)>1 else 260_000_000
class Lim:
    def __init__(s,f,n): s.f,s.n=f,n
    def read(s,k=-1):
        if s.n<=0: return b""
        k = s.n if k<0 else min(k,s.n)
        d=s.f.read(k); s.n-=len(d); return d
r=urllib.request.urlopen(URL)
tf=tarfile.open(fileobj=bz2.BZ2File(Lim(r,LIMIT)),mode="r|")
n=0
try:
    for m in tf:
        if m.isfile():
            p=os.path.join("lj",m.name); os.makedirs(os.path.dirname(p),exist_ok=True)
            with open(p,"wb") as o: o.write(tf.extractfile(m).read()); n+=1
except Exception as e:
    print("stopped:",type(e).__name__,e)
print("files",n)
