import json,re,sys,subprocess,numpy as np,cv2,soundfile as sf
from PIL import Image,ImageDraw,ImageFont
from scipy.signal import butter,sosfilt,resample_poly
from edl import *; from snap import snap
FPS=30;W,H=1080,1920;SR=48000;D=json.load(open('dur.json'));q=lambda x:round(x*FPS)/FPS
TX={l.split('|',1)[0]:l.strip().split('|',1)[1] for l in open('script.txt') if '|' in l and not l.startswith('CLIP')}
VS={s[1]:s[2] for s in SEQ if s[0]=='vo'}
CL['c_sorry']=(1580.0,1588.4,"I'm sorry, officer. I was just putting up my top. I didn't think...|Well, the next time, think.|I'll let you go now, but watch your step in the future.",(1583.6,1585.3))
VS.update(s1a=[(1381.2,2084)],s1b=[1992,1964],s2a=[1566,1574.5],s2b=[1698,1925,1946],s2c=[1975,2014.1],s3a=[1452,1486],s3b=[1525])
SH={'seat':(('SAME CAR.','SAME SEAT.'),['s1a','c_sprawl','c_body','s1b','c_ride'],''),
'police':(('HE GOT AWAY WITH IT.','THEN HE STOPPED.'),['s2a','c_sorry','s2b','c_ride','s2c','c_body'],''),
'steps':(('HE BECOMES A THIEF','ONE STEP AT A TIME'),['s3a','b4','b5','c_police','s3b'],'')}
fo=lambda s:ImageFont.truetype('fonts/Anton-Regular.ttf',s)
def grade(g):
    p=max(np.percentile(g,99.3),60); lo=max(np.percentile(g,1)-2,14); k=min(238/(p-lo),2.5)/1.0; m=np.clip((np.arange(256)-lo)*k/255,0,1); med=np.median(g); gm=.78 if med<48 else (.9 if med<80 else 1.0); return (m**gm*246).astype('u1')

def rd(src,n):
    b=subprocess.run(['ffmpeg','-v','error','-ss',f'{src:.3f}','-i','src/film.mp4','-an','-vf',f'fps={FPS},hqdn3d=1.5:1:4:4,format=gray','-frames:v',str(n),'-f','rawvideo','-'],capture_output=True).stdout
    a=np.frombuffer(b,'u1').reshape(-1,480,640); return a if len(a)==n else np.concatenate([a,np.repeat(a[-1:],n-len(a),0)])
MAN=json.load(open('manx.json'))
def facex(a,key):
    if key in MAN: return MAN[key]
    return 320.
def sents(i):  # sentence timing from the pauses in the voice
    a,_=sf.read(f'vo/{i}.wav'); P=[p for p in re.split(r'(?<=[.?!])\s+',TX[i]) if p]; sr=24000; h=240
    e=np.array([abs(a[k:k+h]).max() for k in range(0,len(a),h)]); s=e<.015; gaps=[];k=0
    while k<len(s):
        j=k
        while j<len(s) and s[j]: j+=1
        if j-k>=12 and k>0 and j<len(s): gaps.append(((k+j)/2*.01,(j-k)*.01))
        k=max(j,k+1)
    c=np.cumsum([len(p) for p in P])/sum(map(len,P))*len(a)/sr; b=[0]
    for x in c[:-1]:
        g=[z for z in gaps if abs(z[0]-x)<1.3 and z[0]>b[-1]+.2]; b.append(max(g,key=lambda z:z[1]-.25*abs(z[0]-x))[0] if g else x)
    b.append(len(a)/sr); return [(b[k],b[k+1],p) for k,p in enumerate(P)]
def chunks(p,n=3):
    w=p.split(); o=[];c=[]
    for x in w:
        c.append(x)
        if len(c)>=n or x[-1] in ',.?!' or len(' '.join(c))>16: o.append(' '.join(c)); c=[]
    if c: o.append(' '.join(c))
    return o
def text(lines,size,cols,y,st=8):
    im=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(im)
    for l,c in zip(lines,cols):
        s=size
        while d.textlength(l,font=fo(s))>W-120: s-=4
        d.text((W/2,y),l,font=fo(s),fill=c,anchor='mm',stroke_width=st,stroke_fill=(0,0,0,255)); y+=int(size*1.28)
    a=np.asarray(im); b=im.getbbox(); return a[b[1]:b[3],b[0]:b[2],:3].astype('f4'),a[b[1]:b[3],b[0]:b[2],3:].astype('f4')/255,b
def put(f,L):
    c,a,b=L; r=f[b[1]:b[3],b[0]:b[2]]; r[:]=(r*(1-a)+c*a).astype('u1')
wh=(244,240,230,255); red=(235,52,46,255); ye=(255,226,120,255)
f_=lambda k,c,o=2:butter(o,c,k,fs=SR,output='sos')
def make(n,stills):
    title,seq,_=SH[n]; t=0; shots=[];ev=[];aud=[]
    for i in seq:
        if i in CL:
            a,b,txt,sp=CL[i]
            d=q(b-a); P_=[a]+[c for c in __import__('snap').C if a+.3<c<a+d-.3]+[a+d]; [shots.append((q(t+u-a),q(t+v-a),u+(.04 if u>a else 0),'c')) for u,v in zip(P_,P_[1:])]; aud.append((t,'c',a,d)); L=txt.split('|'); sp=list(sp) if isinstance(sp,tuple) else ([sp] if sp else []); bb=[a]+sp+[a+99]
            for k,l in enumerate(L):
                if l and bb[k]<b:
                    e=min(bb[k+1],a+d); w=l.split(); hs=[' '.join(w[z:z+4]) for z in range(0,len(w),4)]; tot=sum(map(len,hs)); c=bb[k]
                    for h in hs: z=c+(e-bb[k])*len(h)/tot; ev.append((t+c-a,t+z-a,h.upper(),ye)); c=z
        else:
            d=q(D[i]+.18); S=list(VS[i])
            for k,x in enumerate(S): u,v=q(t+d*k/len(S)),q(t+d*(k+1)/len(S)); shots.append((u,v,x if isinstance(x,tuple) else snap(x,v-u),'v'))
            aud.append((t+.04,'v',i,d))
            for u,v,p in sents(i):
                hs=chunks(p); tot=sum(len(h)+2 for h in hs); c=u
                for h in hs: z=c+(v-u)*(len(h)+2)/tot; ev.append((t+.04+c,t+.04+z,h.upper().rstrip('.,'),wh)); c=z
        t=q(t+d)
    body=t; T=q(t+1.8); shots.append((t,T,shots[-1][2],'e')); print(n,'length',T,len(shots))
    cache={}; ttl=text(title,92,(wh,red),150); end=text(('FULL BREAKDOWN','ON THE CHANNEL'),120,(wh,red),860)
    p=None if stills else subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','30','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','faster','-crf','19','-maxrate','12M','-bufsize','18M','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',f'sh/{n}_v.mp4'],stdin=subprocess.PIPE)
    fr=0
    for k,(a,b,src,kd) in enumerate(shots):
        N=round((b-a)*30); two=isinstance(src,tuple); g=rd(src[0] if two else src,N); g2=rd(src[1],N) if two else None; lut=grade(cv2.resize(g[N//2],(320,240))[110 if two else 0:]); lut2=grade(g2[N//2]) if two else None; fx=facex(g,f'{n}{k}'); 
        if stills: full=cv2.resize(cv2.LUT(g[N//2],lut),(320,240)); [cv2.line(full,(z,0),(z,12),255,1) for z in range(50,320,50)]; cv2.putText(full,str(k),(5,45),0,1,255,2); make.F.append(full)
        fh=1330; s0=fh/470; im=[]
        for j in range(N):
            if stills and j!=N//2: fr+=1; continue
            z=1.0+.05*j/N; s=s0*z; half=W/2/s; cx=min(max(fx,half+6),640-half-6); x=cv2.LUT(g[j],lut)
            M=np.float32([[s,0,W/2-cx*s],[0,s,fh/2-238*s]]); f=cv2.warpAffine(x,M,(W,fh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); f=cv2.addWeighted(f,1.4,cv2.GaussianBlur(f,(0,0),2.4),-.4,0)
            if two:
                f=np.zeros((fh,W),'u1')
                for q_,(y,l_,cx_) in enumerate(((g[j],lut,150),(g2[j],lut2,175))):
                    s_=660/480*1.75*z; M=np.float32([[s_,0,W/2-(cx_+85)*s_],[0,s_,330-(320 if q_==0 else 275)*s_]]); f[q_*670:q_*670+660]=cv2.warpAffine(cv2.LUT(y,l_),M,(W,660),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
            F=np.zeros((H,W),'u1'); F[320:320+fh]=f
            if kd=='e': F=(F*.25).astype('u1')
            c=cv2.merge([F,(F*.985).astype('u1'),(F*.94).astype('u1')]); T_=a+j/30
            if kd=='e': put(c,end)
            else:
                put(c,ttl)
                for u,v,l,co in ev:
                    if u<=T_<v:
                        if (l,co) not in cache: cache[(l,co)]=text((l,),118 if co==wh else 92,(co,),1420,12)
                        put(c,cache[(l,co)]); break
            if stills: im.append(cv2.resize(c,(216,384),interpolation=cv2.INTER_AREA)); cv2.putText(im[-1],str(k),(5,60),0,.7,(0,255,0),2)
            else: p.stdin.write(c.tobytes())
            fr+=1
        if stills: make.S.append(im[0])
    if stills:
        Q=make.F; Q+=[np.zeros_like(Q[0])]*(-len(Q)%6); cv2.imwrite(f'ss/{n}_f.jpg',np.vstack([np.hstack(Q[z:z+6]) for z in range(0,len(Q),6)])); S=make.S; S+= [np.zeros_like(S[0])]*(-len(S)%12); cv2.imwrite(f'ss/{n}.jpg',np.vstack([np.hstack(S[z:z+12]) for z in range(0,len(S),12)])[...,::-1]); return
    p.stdin.close(); p.wait()
    M=int(T*SR); v=np.zeros(M+SR*30,'f4'); mus,_=sf.read('mus.wav'); ms={'seat':282,'police':168,'steps':110}[n]; m=mus[int(ms*SR):int(ms*SR)+M].astype('f4').copy(); shotk=None
    for tt,k,x,d in aud:
        if k=='v': y,_=sf.read(f'vo/{x}.wav'); y=resample_poly(y,2,1); y=sosfilt(f_('high',75),y); y=y+.18*sosfilt(f_('high',3500),y); y=y/np.sqrt((y[abs(y)>.02]**2).mean())*.13
        else:
            y=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',str(x),'-t',str(d),'-i','src/film.mp4','-vn','-ac','1','-ar','48000','-af','highpass=f=110,lowpass=f=7500,afftdn=nr=8:nf=-45','-f','f32le','-'],capture_output=True).stdout,'f4').copy()
            y=y/np.sqrt((y[abs(y)>.02]**2).mean())*.12; y=np.tanh(y*1.6)/1.6; z=1200; y[:z]*=np.linspace(0,1,z); y[-z:]*=np.linspace(1,0,z)
        o=int(tt*SR); v[o:o+len(y)]+=y
    m[-SR:]*=np.linspace(1,0,SR); sf.write(f'sh/{n}.wav',np.stack([(v[:M]+m*.8)]*2,1),SR,subtype='FLOAT')
    subprocess.run(['ffmpeg','-v','error','-y','-i',f'sh/{n}_v.mp4','-i',f'sh/{n}.wav','-af','loudnorm=I=-14:TP=-1.2:LRA=9,aresample=48000','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',f'sh/{n}.mp4'],check=True)
for n in (sys.argv[2:] or SH): make.S=[]; make.F=[]; make(n,sys.argv[1]=='s')
