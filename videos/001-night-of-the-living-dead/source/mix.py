import json,numpy as np,soundfile as sf,subprocess
from scipy.signal import butter,sosfilt,sosfiltfilt,resample_poly,fftconvolve
SR=48000; tl=json.load(open('tl.json')); T=tl['TOT']; N=int(T*SR)+SR; T0=tl['T0']; r=np.random.default_rng(3)
f=lambda k,c,o=2:butter(o,c,k,fs=SR,output='sos')
v=np.zeros(N,'f4')
for t,i in tl['vo']:
    a,_=sf.read(f'vo/{i}.wav'); a=resample_poly(a,2,1); a=sosfilt(f('high',75),a); lo=sosfilt(f('low',220),a); a=a+.25*lo; hi=sosfilt(f('high',3500),a); a=a+.18*hi
    a=a/np.sqrt((a[abs(a)>.02]**2).mean())*.13; k=int(t*SR); v[k:k+len(a)]+=a
env=np.sqrt(np.maximum(sosfilt(f('low',12,1),v**2),0))+1e-6; g=np.where(env>.14,(env/.14)**-.35,1); v=v*g
c=np.zeros(N,'f4')
for t,s,d in tl['clips']:
    x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(s),'-t',str(d),'-i','src/f480','-vn','-ac','1','-ar','48000','-af','highpass=f=110,lowpass=f=7500,afftdn=nr=8:nf=-45','-f','f32le','-'],capture_output=True).stdout,'f4').copy()
    x=x/np.sqrt((x[abs(x)>.02]**2).mean())*.12; x=np.tanh(x*1.6)/1.6; n=int(.025*SR); x[:n]*=np.linspace(0,1,n); x[-n:]*=np.linspace(1,0,n); k=int(t*SR); c[k:k+len(x)]+=x
# original score, synthesised here: low strings, sub pulse, sparse piano
tt=np.arange(N)/SR; m=np.zeros(N,'f4')
def pad(fr,a,b,amp,cut=600,fin=2.5):
    i,j=int(a*SR),min(N,int(b*SR)); t=tt[i:j]; x=np.zeros(j-i)
    for d in (-.35,.0,.31,.62):
        ph=r.random(); w=fr*(1+d*.004); x+=2*((t*w+ph)%1)-1
    x=sosfilt(f('low',cut),x)*(.82+.18*np.sin(2*np.pi*.11*t+r.random()*6)); e=np.minimum(1,np.minimum((t-a)/fin,(b-t)/fin)).clip(0,1); m[i:j]+=(x*e*amp).astype('f4')
def pno(fr,a,amp=.09):
    i=int(a*SR); n=min(N-i,6*SR); t=np.arange(n)/SR; x=sum(np.sin(2*np.pi*fr*h*(1+.0004*h*h)*t)*np.exp(-t*(.7+.55*h))/h**1.4 for h in range(1,8)); m[i:i+n]+=(x*amp*np.minimum(1,t/.004)).astype('f4')
def boom(a,amp=.5):
    i=int(a*SR); n=min(N-i,int(2.6*SR)); t=np.arange(n)/SR; x=np.sin(2*np.pi*(38*t+16*(1-np.exp(-t*9))))*np.exp(-t*1.9)+.25*sosfilt(f('low',900),r.normal(0,1,n))*np.exp(-t*7); m[i:i+n]+=(x*amp*.55).astype('f4')
def riser(b,L=1.6,amp=.06):
    i=int((b-L)*SR); n=int(L*SR); t=np.linspace(0,1,n); x=sosfilt(f('band',(500,3800)),r.normal(0,1,n))*t**3; m[i:i+n]+=(x*amp).astype('f4')
D,F_,A_,Bb,G_,E_,C_=73.42,87.31,110,116.54,98,82.41,65.41
secs={s[1]:s[0] for s in tl['secs']}; a=T0; shot=a['c_shot']
ch=[[D/2,D,A_],[D/2,D,F_*2],[Bb/2,D,Bb],[C_/1,G_,E_*2],[D/2,A_,D*2]]
bounds=[(0,secs['title']),(secs['title']+.1,secs['THE ARGUMENT']),(secs['THE ARGUMENT']+.1,secs['THE BILL']),(secs['THE BILL']+.1,secs['THE CELLAR']),(secs['THE CELLAR']+.1,secs['THE WINDOW']),(secs['THE WINDOW']+.1,shot-1)]
for q,(x,y) in enumerate(bounds):
    L=11.; n=max(1,round((y-x)/L)); L=(y-x)/n
    for k in range(n):
        for w,fr in enumerate(ch[(k+q)%5]): pad(fr,x+k*L-(1 if k else 0),x+(k+1)*L+1,[.05,.03,.018][w]*(1.1 if q==3 else 1),420 if q!=3 else 650)
for x,y,bpm in ((a['c1'],a['c2']+15,62),(a['c5'],a['c9']+7,84),(a['e4'],shot-.6,58)):   # heartbeat
    z=x
    while z<y:
        for o,am in ((0,.2),(.21,.12)):
            i=int((z+o)*SR); n=int(.4*SR); t=np.arange(n)/SR; m[i:i+n]+=(np.sin(2*np.pi*(46*t+5*(1-np.exp(-t*30))))*np.exp(-t*12)*am).astype('f4')
        z+=60/bpm
mel=[D*4,F_*4,A_*4,G_*4,F_*4,D*4,E_*4,C_*4]
z=a['a1']+1; k=0
while z<a['b1']-3: pno(mel[k%8]/ (1 if k%3 else 2),z,.05); z+=3.7; k+=1
z=a['f1']; k=0
while z<T-5:
    pno(mel[k%8]/2,z,.085); pno(mel[(k+2)%8],z+1.55,.04); z+=4.4; k+=1
    if k%2==0: pad([D/2,Bb/2,C_][k//2%3],z-4,min(z+9,T),.04,300)
for n,x in secs.items():
    if n!='end': boom(x,.55); riser(x)
for x in (a['c6'],a['d2'],a['h2']-3.05): boom(x,.38)
ir=r.normal(0,1,int(2.2*SR))*np.exp(-np.arange(int(2.2*SR))/SR*2.6); ir=sosfilt(f('low',3000),ir); ir/=np.sqrt((ir**2).sum()); m=m*.8+.35*fftconvolve(m,ir)[:N].astype('f4')
# duck under speech; dead silence just after the gunshot
sp=sosfiltfilt(f('low',2.2,1),(np.abs(v)+np.abs(c)>.02).astype('f8')).clip(0,1); m*=(1-.55*sp)*.36
s0=int(shot*SR); e0=int(a['f1']*SR); ramp=np.ones(N); ramp[s0:e0]=0; k=int(1.2*SR); ramp[s0-k:s0]=np.linspace(1,0,k); m*=ramp.astype('f4')
fo=int(3*SR); m[int(T*SR)-fo:int(T*SR)]*=np.linspace(1,0,fo); m[int(T*SR):]=0
db=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9); print('vo',db(v),'clip',db(c),'music',db(m),'peak m',abs(m).max())
sf.write('mus.wav',m[:int(T*SR)],SR); sf.write('mix.wav',np.stack([v+c+m]*2,1)[:int(T*SR)],SR,subtype='FLOAT')
