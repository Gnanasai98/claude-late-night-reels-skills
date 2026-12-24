import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
W,H=1280,720
def lv(g,a=27,k=1.): x=np.clip((g.astype('f4')-a)/(255-a),0,1)**k; return x
h=lv(cv2.imread('/tmp/v3/c5.png',0),20,1.0)
s=1.72; M=np.float32([[s,0,880-300*s],[0,s,362-215*s]]); f=cv2.warpAffine(h,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
b=cv2.GaussianBlur(f,(0,0),2.4); f=np.clip(f*1.7-b*.7,0,1)
yy,xx=np.mgrid[0:H,0:W].astype('f4'); f=np.clip(f*1.25,0,1)*np.clip((xx-430)/300,0,1)
rgb=np.stack([f*255,f*246,f*230],2)
glow=np.exp(-(((xx-1270)/200)**2+((yy-250)/420)**2))*45; rgb[...,0]+=glow; rgb[...,1]+=glow*.1; rgb[...,2]+=glow*.1
rgb+=np.random.default_rng(1).normal(0,4,(H,W,1)); im=Image.fromarray(np.clip(rgb,0,255).astype('u1')); d=ImageDraw.Draw(im)
A=lambda s:ImageFont.truetype('/tmp/v2/fonts/Anton-Regular.ttf',s)
d.text((48,60),'THE CAR WAS',font=A(104),fill=(244,240,230)); d.text((48,186),'BAD LUCK.',font=A(104),fill=(244,240,230))
d.rectangle((40,360,640,596),fill=(214,32,32)); d.text((340,478),"SHE WASN'T",font=A(126),fill=(255,255,255),anchor='mm')
im.save('/tmp/v3/thumb.jpg',quality=93); im.resize((320,180)).save('/tmp/v3/thumb_s.png')
