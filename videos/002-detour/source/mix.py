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
    x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(s),'-t',str(d),'-i','src/film.mp4','-vn','-ac','1','-ar','48000','-af','highpass=f=110,lowpass=f=7500,afftdn=nr=8:nf=-45','-f','f32le','-'],capture_output=True).stdout,'f4').copy()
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
secs=[(s[0],s[1]) for s in tl['secs']]; a=T0
N_={n:16.3516*2**((i+12*o)/12) for o in range(1,7) for i,n in enumerate([x+str(o) for x in ('C','Cs','D','Eb','E','F','Fs','G','Ab','A','Bb','B')])}
# C minor, slow noir changes: Cm9, Ab, Fm, G7b9
CH=[('C2','G2','Eb3','D4'),('Ab1','Eb2','C3','G3'),('F1','C3','Ab3','G4'),('G1','F2','B2','Ab3')]
bound=[0]+[x for x,_ in secs]; 
def bass(fr,t0,am=.10):
    i=int(t0*SR); n=min(N-i,int(1.6*SR)); t=np.arange(n)/SR; x=(np.sin(2*np.pi*fr*t)+.35*np.sin(4*np.pi*fr*t))*np.exp(-t*2.6)*np.minimum(1,t/.006); m[i:i+n]+=(x*am).astype('f4')
def brush(t0,am=.012):
    i=int(t0*SR); n=min(N-i,int(.25*SR)); t=np.arange(n)/SR; m[i:i+n]+=(sosfilt(f('band',(2500,8000)),r.normal(0,1,n))*np.exp(-t*16)*am).astype('f4')
bar=5.2; k=0; z=0.
walk={'THE FIRST CAR','HE GETS AWAY WITH IT','THE SECOND CAR','THE CASE FOR FATE'}
def sec(t):
    return [n for x,n in [(0,'hook')]+secs if x<=t][-1]
while z<T-4:
    c_=CH[k%4]; tense=sec(z) in('WHY HE RUNS','TWO DOORS','WHAT HE NOTICES')
    for w,n_ in enumerate(c_[:3]): pad(N_[n_],max(0,z-.6),min(T,z+bar+.8),[.04,.028,.018][w],520 if tense else 380,1.6)
    if sec(z) in walk:
        w_=[N_[c_[0]]*2,N_[c_[1]],N_[c_[0]]*2*1.1225,N_[c_[1]]*.9439]
        for q in range(4): bass(w_[q],z+q*bar/4); brush(z+q*bar/4+bar/8); 
    elif tense:
        for q in range(8): bass(N_['C2'],z+q*bar/8,.05 if q%2 else .085)
    if k%2==0: pno(N_[c_[3]]*2,z+.9,.045); pno(N_[c_[2]]*2,z+2.3,.035)
    elif k%4==3: pno(N_['Eb5'],z+1.6,.035); pno(N_['D5'],z+2.5,.035); pno(N_['B4'],z+3.4,.035)
    z+=bar; k+=1
for x,n in secs:
    if n!='end': boom(x,.42); riser(x)
for x in (a['h2']-.05,a['i8'],a['a6']+.9): boom(x,.4)
ir=r.normal(0,1,int(2.2*SR))*np.exp(-np.arange(int(2.2*SR))/SR*2.6); ir=sosfilt(f('low',3000),ir); ir/=np.sqrt((ir**2).sum()); m=m*.8+.35*fftconvolve(m,ir)[:N].astype('f4')
# duck under speech; dead silence just after the gunshot
sp=sosfiltfilt(f('low',2.2,1),(np.abs(v)+np.abs(c)>.02).astype('f8')).clip(0,1); m*=(1-.55*sp)*.36
fo=int(3*SR); m[int(T*SR)-fo:int(T*SR)]*=np.linspace(1,0,fo); m[int(T*SR):]=0
db=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9); print('vo',db(v),'clip',db(c),'music',db(m),'peak m',abs(m).max())
sf.write('mus.wav',m[:int(T*SR)],SR); sf.write('mix.wav',np.stack([v+c+m]*2,1)[:int(T*SR)],SR,subtype='FLOAT')
