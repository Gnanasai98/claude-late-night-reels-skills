import json,os,numpy as np,soundfile as sf
from kokoro_onnx import Kokoro
k=Kokoro('/tmp/tts/kokoro-v1.0.onnx','/tmp/tts/voices-v1.0.bin'); SR=24000; os.makedirs('vo',exist_ok=True); r={}
import sys
r=json.load(open("dur.json"))
for l in open('script.txt'):
    l=l.strip()
    if not l or l[0]=='#' or l.startswith('CLIP'): continue
    i,s=l.split("|",1)
    if i not in sys.argv[1:]: continue
    s=s.replace("It's 1968","It's nineteen sixty-eight").replace('this is 1968','this is nineteen sixty-eight').replace('Barbra','Barbara')
    a,_=k.create(s,voice='am_michael',speed=1.0,lang='en-us'); a=np.asarray(a,'f4'); nz=np.where(abs(a)>.01)[0]; a=a[max(0,nz[0]-600):nz[-1]+1800]
    sf.write(f'vo/{i}.wav',a,SR); r[i]=len(a)/SR
json.dump(r,open('dur.json','w')); print(len(r),sum(r.values()))
