import json,subprocess,sys,numpy as np,cv2,soundfile as sf
from PIL import Image,ImageDraw,ImageFont
from scipy.signal import butter,sosfilt,resample_poly
from edl import *; from snap import snap
FPS=30; W,H=1920,1080; SR=48000; D=json.load(open('dur.json')); SRC='src/film.mp4'
A='fonts/Anton-Regular.ttf'; I='/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
F=lambda p,s:ImageFont.truetype(p,s)
# ---------- timeline
shots=[];events=[];t=0.;vo=[];clips=[];secs=[];T0={}
q=lambda x:round(x*FPS)/FPS
for s in SEQ:
    k=s[0]
    if k=='vo':
        d=q(D[s[1]]+(.55 if s[1] in('h2','a6','d4','e9','i8','c7') else .3)); vo.append((t+.08,s[1])); T0[s[1]]=t
        n=len(s[2]); e=[q(t+d*i/n) for i in range(n+1)]
        for i,x in enumerate(s[2]): shots.append((e[i],e[i+1],x if isinstance(x,tuple) else snap(x,e[i+1]-e[i]),'vo'))
    elif k=='clip':
        a,b,txt,sp=CL[s[1]]; d=q(b-a); clips.append((t,a,d)); T0[s[1]]=t; shots.append((t,t+d,a,'clip'))
        L=txt.split('|'); sp=list(sp) if isinstance(sp,tuple) else ([sp] if sp else []); b2=[a]+sp+[a+d]
        for i,l in enumerate(L):
            if l: events.append((t+b2[i]-a,t+b2[i+1]-a,'sub',l))
    elif k=='title': d=3.; shots.append((t,t+d,940,'card')); events.append((t,t+d,'title','')); secs.append((t,'title'))
    elif k=='card': d=q(1.6); shots.append((t,t+d,s[2],'card')); events.append((t,t+d,'card',s[1])); secs.append((t,s[1]))
    elif k=='film': d=s[3]; shots.append((t,t+d,s[2],'clip'))
    elif k=='end': d=12.; shots.append((t,t+d,1925,'card')); events.append((t,t+d,'end','')); secs.append((t,'end'))
    t=q(t+d)
TOT=t; print('total',TOT,len(shots))
# name tags, scoreboard, big words
tag=lambda i,o,d,x:events.append((T0[i]+o,T0[i]+o+d,'tag',x))
tag('h1',.2,3.2,'AL ROBERTS'); tag('a1',.3,4,'DETOUR  /  1945'); tag('a2',2.6,2.6,'SUE'); tag('a3',2.4,3.2,'CHARLES HASKELL')
big=lambda i,o,d,x:events.append((T0[i]+o,T0[i]+o+d,'big',x))
big('h2',0,1.6,'THE WRONG CAR.'); big('c2',D['c2']-1.0,1.2,'HIS PARKING.'); big('d4',D['d4']-1.5,1.9,'THIS ONE, HE DOES.'); big('i8',.1,2.,'HE WAS THAT CAR.')
b4=[l.split('|')[1].strip() for l in open('script.txt') if l.startswith('b4|')][0]; o=0
for n_,(w_,p_) in enumerate(zip(('THE BODY','THE CAR','THE MONEY','THE LICENSE','THE SUIT'),[x+'.' for x in b4.rstrip('.').split('. ')])):
    z_=(len(p_)+1)/(len(b4)+1)*D['b4']; tag('b4',o+z_*.35,z_*.65,f'{n_+1}.  {w_}'); o+=z_
split=[(T0['e7'],T0['c_sprawl'],'HASKELL','VERA'),(T0['i8'],T0['i9'],'HASKELL STOPS FOR AL','AL STOPS FOR VERA')]
for a_,b_,l_,r_ in split: events.append((a_,b_,'split',l_+'|'+r_))
S=[('H','HASKELL STOPS FOR AL',T0['a3']+1.6,'CAR 1'),('B','AL STOPS FOR VERA',T0['d4']+3.,'CAR 2'),('H','POLICE STOP FOR AL',T0['c_never']+8.6,'CAR 3')]
json.dump(dict(T0=T0,TOT=TOT,secs=secs,vo=vo,clips=clips,S=[list(x) for x in S]),open('tl.json','w'))
# subtitles file for the narration
txt={l.split('|',1)[0]:l.strip().split('|',1)[1] for l in open('script.txt') if '|' in l and not l.startswith('CLIP')}
def ts(x): return '%02d:%02d:%06.3f'%(x//3600,x%3600//60,x%60)
import re
out=[]
for a,i in vo:
    P=[p for p in re.split(r'(?<=[.?!])\s+',txt[i]) if p]; n=sum(map(len,P)); c=a
    for p in P: e=c+D[i]*len(p)/n; out.append((c,e,p)); c=e
for e in events:
    if e[2]=='sub': out.append((e[0],e[1],'- '+e[3]))
out.sort(); open('captions.srt','w').write('\n'.join(f"{n+1}\n{ts(a).replace('.',',')} --> {ts(b).replace('.',',')}\n{p}\n" for n,(a,b,p) in enumerate(out)))
if '--tl' in sys.argv: sys.exit()
# ---------- text layers (RGBA cached)
C={}
def layer(kind,x):
    if (kind,x) in C: return C[(kind,x)]
    im=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(im); red=(214,40,40,255); wh=(244,240,230,255)
    if kind=='sub':
        f=F(I,46); ls=[]; cur=''
        for w in x.split():
            if d.textlength(cur+' '+w,font=f)>1180: ls.append(cur); cur=w
            else: cur=(cur+' '+w).strip()
        ls.append(cur); y=H-70-62*len(ls)
        for l in ls: d.text((W/2,y),l,font=f,fill=(255,226,120,255),anchor='ma',stroke_width=5,stroke_fill=(0,0,0,255)); y+=62
    elif kind=='tag':
        f=F(A,44); w=d.textlength(x,font=f); d.rectangle((280,H-168,280+w+56,H-92),fill=(12,12,12,235)); d.rectangle((280,H-168,290,H-92),fill=red); d.text((312,H-130),x,font=f,fill=wh,anchor='lm')
    elif kind=='big':
        f=F(A,210 if len(x)<12 else 150); d.text((W/2,H/2),x,font=f,fill=wh,anchor='mm',stroke_width=10,stroke_fill=(0,0,0,255))
    elif kind=='card': f=F(A,170 if len(x)<14 else 140); d.text((W/2,H/2-10),x,font=f,fill=wh,anchor='mm'); w=d.textlength(x,font=f); d.rectangle((W/2-w/2,H/2+118,W/2+w/2,H/2+128),fill=red)
    elif kind=='title':
        for i,(l,c) in enumerate((('HE BLAMES',wh),('THE WRONG',wh),('CAR',red))): d.text((W/2,H/2-215+215*i),l,font=F(A,185),fill=c,anchor='mm')
    elif kind=='split':
        for cx,l in zip((480,1440),x.split('|')): f=F(A,64); w=d.textlength(l,font=f); d.rectangle((cx-w/2-28,56,cx+w/2+28,148),fill=(12,12,12,235)); d.rectangle((cx-w/2-28,142,cx+w/2+28,148),fill=red); d.text((cx,99),l,font=f,fill=wh,anchor='mm')
    elif kind=='end':
        d.text((W/2,150),'FATE, OR AL?',font=F(A,110),fill=wh,anchor='mm'); d.text((W/2,250),'Tell me in the comments',font=F(I,44),fill=(200,196,188,255),anchor='mm')
    a=np.asarray(im); al=a[...,3:].astype('u2'); b=im.getbbox(); r=(a[b[1]:b[3],b[0]:b[2],:3].astype('f4'),a[b[1]:b[3],b[0]:b[2],3:].astype('f4')/255,b); C[(kind,x)]=r; return r
def put(fr,L,al=1.,dy=0):
    rgb,a,b=L; r=fr[b[1]+dy:b[3]+dy,b[0]:b[2]]; m=a*al; r[:]=(r*(1-m)+rgb*m).astype('u1')
def board(t):
    st=tuple(x for x in S if t>=x[2])
    if not st or t>=T0['c_fate'] or any(u<=t<v for u,v,_,_ in split): return None
    if ('bd',st) in C: return C[('bd',st)]
    im=Image.new('RGBA',(W,H)); d=ImageDraw.Draw(im); yy_={'H':70,'B':70}
    for side,x,_,nm in st:
        cx=120 if side=='H' else W-120; y=yy_[side]; f=F(A,40)
        d.text((cx,y),nm,font=F(A,60),fill=(244,240,230,255),anchor='mm'); d.rectangle((cx-85,y+42,cx+85,y+47),fill=(214,40,40,255)); y+=88
        w=x.split(); i_=[k for k,v in enumerate(w) if v in('STOPS','STOP')][0]
        for l in (' '.join(w[:i_]),w[i_],' '.join(w[i_+1:])): d.text((cx,y),l,font=f,fill=(226,220,206,255),anchor='ma'); y+=52
        yy_[side]=y+95
    a=np.asarray(im); C[('bd',st)]=(a[...,:3].astype('f4'),a[...,3:].astype('f4')/255); return C[('bd',st)]
# ---------- video
def grade(g):
    p=max(np.percentile(g,99.3),60); lo=max(np.percentile(g,1)-2,14); k=min(238/(p-lo),2.5)/1.0; m=np.clip((np.arange(256)-lo)*k/255,0,1); med=np.median(g); gm=.78 if med<48 else (.9 if med<80 else 1.0); return (m**gm*246).astype('u1')
yy,xx=np.mgrid[0:H,0:1440]; vig=(1-.30*(((xx-720)/720)**2*.6+((yy-540)/540)**2*.5)); vig=(vig*256).astype('u2')
rng=np.random.default_rng(1); G=[cv2.resize(rng.normal(0,3.6,(H//2,W//2)).astype('f4'),(W,H)).astype('i1') for _ in range(8)]
fadeL=np.ones((1,W,1),'f4')
def reader(src,n):
    p=subprocess.Popen(['ffmpeg','-v','error','-ss',f'{src:.3f}','-i',SRC,'-an','-vf',f'fps={FPS},hqdn3d=1.5:1:4:4,format=gray','-frames:v',str(n),'-f','rawvideo','-'],stdout=subprocess.PIPE); last=np.zeros((480,640),'u1')
    for _ in range(n):
        b=p.stdout.read(640*480)
        if len(b)==640*480: last=np.frombuffer(b,'u1').reshape(480,640)
        yield last
    p.stdout.close(); p.kill(); p.wait()
def film(g,z,lut):
    g=cv2.LUT(g,lut); s=1440/640*z; M=np.array([[s,0,720-320*s],[0,s,540-240*s]],'f4')
    x=cv2.warpAffine(g,M,(1440,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); bl=cv2.GaussianBlur(x,(0,0),2.2); x=cv2.addWeighted(x,1.45,bl,-.45,0)
    x=((x*vig.astype('u4'))>>8).astype('u1')
    b=cv2.resize(g,(96,54)); b=cv2.GaussianBlur(b,(0,0),4); b=cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC); b=(b*.26).astype('u1')
    b[:,240:1680]=x; b[:,236:240]=0; b[:,1680:1684]=0; return b
def frames(want=None):
    from bisect import bisect
    for i,(a,b,src,kind) in enumerate(shots):
        n=round((b-a)*FPS); f0=round(a*FPS)
        if want is not None and not any(f0<=w<f0+n for w in want): continue
        still=kind=='card'; out=i%2
        two=isinstance(src,tuple); rd=zip(reader(src[0],n),reader(src[1],n)) if two else reader(src,n); L=None
        for j,g in enumerate(rd):
            fr=f0+j
            if want is not None and fr not in want: continue
            t=fr/FPS; u=j/max(n-1,1); z=1.02+(.045*(u if not out else 1-u) if kind=='vo' else (.02*u if kind=='clip' else .06*u))
            if L is None: L=[grade(cv2.resize(y,(320,240))[(110 if two and 1300<src[0]<1500 and y is g[0] else 0):]) for y in (g if two else (g,))]
            if two:
                x=np.zeros((H,W),'u1')
                for q_,y in enumerate(g):
                    s_=1080/480*z; cx={0:[212,235],1:[330,340]}[int(src[0]<1000)][q_]; M=np.array([[s_,0,476-cx*s_],[0,s_,540-240*s_]],'f4'); y=cv2.warpAffine(cv2.LUT(y,L[q_]),M,(952,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); x[:,q_*968:q_*968+952]=y
            else: x=film(g,z,L[0])
            if still: x=(cv2.GaussianBlur(cv2.resize(x,(480,270)),(0,0),2.2)*.36).astype('u1'); x=cv2.resize(x,(W,H))
            x=np.clip(x.astype('i2')+G[fr%8],0,255).astype('u1')
            c=cv2.merge([x,cv2.LUT(x,(np.arange(256)*.985).astype('u1')),cv2.LUT(x,(np.arange(256)*.94).astype('u1'))])
            bd=board(t)
            if bd is not None and kind!='card':
                for sl in (slice(0,236),slice(1684,W)): r=c[:800,sl]; m=bd[1][:800,sl]; r[:]=(r*(1-m)+bd[0][:800,sl]*m).astype('u1')
            for e0,e1,k,x_ in events:
                if e0<=t<e1:
                    al=min(1,(t-e0)/.12+.05,(e1-t)/.12+.05) if k!='sub' else 1
                    put(c,layer(k,x_),al)
            if t>TOT-1: c=(c*max(0,TOT-t)).astype('u1')
            yield fr,c
if '--stills' in sys.argv:
    want=set(int(float(x)*FPS) for x in sys.argv[sys.argv.index('--stills')+1].split(','))
    for fr,c in frames(want): cv2.imwrite(f'st/{fr/FPS:07.2f}.jpg',c[...,::-1],[1,88])
else:
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-b:v','5600k','-maxrate','14M','-bufsize','20M','-g','60','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','v_tail.mp4' if '--from' in sys.argv else 'v.mp4'],stdin=subprocess.PIPE)
    F0=int(sys.argv[sys.argv.index('--from')+1]) if '--from' in sys.argv else 0; n=F0
    for fr,c in frames(range(F0,round(TOT*FPS)) if F0 else None): assert fr==n; p.stdin.write(c.tobytes()); n+=1
    p.stdin.close(); p.wait(); print('frames',n,n/FPS)
