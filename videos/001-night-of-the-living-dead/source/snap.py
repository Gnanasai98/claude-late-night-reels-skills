import re
C=[float(x) for x in re.findall(r'pts_time:([\d.]+)',open('/tmp/v2/cuts.txt').read())]
def snap(s,d,m=0.45):
    for c in C:
        if s<c<s+m: s=c+0.05
    for c in C:
        if s+d-m<c<s+d+.02: # cut near end: slide earlier if the shot start stays in its shot
            n=c-0.05-d; prev=max([k for k in C if k<=s+.001],default=0)
            if n>=prev: s=n
    return s
