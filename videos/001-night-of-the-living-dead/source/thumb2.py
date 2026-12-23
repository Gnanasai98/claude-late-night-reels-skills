import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
W,H=1280,720
def lv(g,a=27,k=1.): x=np.clip((g.astype('f4')-a)/(255-a),0,1)**k; return x
h=lv(cv2.imread('/tmp/v2/c5.png',0),27,1.15)
s=2.55; M=np.float32([[s,0,860-310*s],[0,s,350-165*s]]); f=cv2.warpAffine(h,M,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
b=cv2.GaussianBlur(f,(0,0),2.4); f=np.clip(f*1.75-b*.75,0,1)
yy,xx=np.mgrid[0:H,0:W].astype('f4')
d=((xx-900)/390)**2+((yy-370)/470)**2; light=np.clip(1.55-d*.95,0,1); mask=np.clip((xx-470)/210,0,1)
f=f*light*mask
f=np.clip((f-.02)*1.18,0,1)
rgb=np.stack([f*255,f*246,f*230],2)
glow=np.exp(-(((xx-1240)/330)**2+((yy-250)/420)**2))*75; rgb[...,0]+=glow; rgb[...,1]+=glow*.1; rgb[...,2]+=glow*.1
rgb+=np.random.default_rng(1).normal(0,4,(H,W,1)); im=Image.fromarray(np.clip(rgb,0,255).astype('u1')); d=ImageDraw.Draw(im)
A=lambda s:ImageFont.truetype('/tmp/v2/fonts/Anton-Regular.ttf',s)
d.text((48,60),'EVERYONE',font=A(104),fill=(244,240,230)); d.text((48,186),'HATES HIM',font=A(104),fill=(244,240,230))
d.rectangle((40,360,610,596),fill=(214,32,32)); d.text((325,478),"HE'S RIGHT",font=A(136),fill=(255,255,255),anchor='mm')
im.save('/tmp/v2/thumb.jpg',quality=93); im.resize((320,180)).save('/tmp/v2/thumb_s.png')
