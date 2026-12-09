import sheet,scene,shot,cam,numpy as np
W=scene.World(.5); W.finish(); shot.defaults(W.P)
sheet.sheet(W,[5,17,30,40,47,54,60,66,72,78,84,92,97,100,101.5,104],'/content/megascale-world/out/t3.jpg',640,360,4,48)
