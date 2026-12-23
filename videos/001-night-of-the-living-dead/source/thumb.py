import subprocess,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
S='/tmp/v2/src/f480'
def fr(t,n):
    subprocess.run(['ffmpeg','-v','error','-y','-ss',str(t),'-i',S,'-frames:v','1','-vf','scale=640:480:flags=lanczos',f'/tmp/v2/{n}.png']); return cv2.imread(f'/tmp/v2/{n}.png',0)
for i,t in enumerate((2596.3,2597.1,2598.4,2599,2599.6,2845.5,4386.6,4397)): fr(t,f'c{i}')
