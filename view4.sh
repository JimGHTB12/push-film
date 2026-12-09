cd /content/megascale-world/out; python3 -c "
import sys
from PIL import Image
p=sys.argv[1]; n=int(sys.argv[2]); a=[Image.open(f'{p}_{k}.jpg') for k in range(n)]; w,h=a[0].size; c=2; g=Image.new('RGB',(c*w,((n+1)//2)*h)); [g.paste(a[k],((k%c)*w,(k//c)*h)) for k in range(n)]; s=min(1,2000/(c*w)); g.resize((int(c*w*s),int(((n+1)//2)*h*s))).save(p+'.jpg',quality=90)" $1 $2
