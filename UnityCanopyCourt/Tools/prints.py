"""Author the museum's print and sign texture atlas from geometric primitives.
This is optional source. Unity consumes the already-authored PNG, not the fonts.
"""
from math import cos, sin, pi
import os
from pathlib import Path
from random import Random
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
FONTS = Path(os.environ["WINDIR"]) / "Fonts"
N = 1024
atlas = Image.new("RGB", (4*N,4*N), "#f2e9d6")
paper, ink, green, clay, gold = "#fff7e2","#163942","#156265","#b64b27","#f2ba58"

def label(p, xy, s, size, col=paper, face="msyhbd.ttc", anchor="mm"):
    p.text(xy, s, fill=col, font=ImageFont.truetype(str(FONTS/face), size), anchor=anchor)

def put(i, image):
    # Leave a guard band between graphics. UVs are inset in the shader.
    atlas.paste(image.resize((N-16,N-16), Image.Resampling.LANCZOS), (i%4*N+8,i//4*N+8))

def seal(p, x, y, r, col):
    for j in [-1,0,1]:
        top = y-r*(.99-.38*abs(j))
        a = x+j*r*.62
        p.rounded_rectangle((a-.24*r,top,a+.24*r,y+r*.75), radius=.24*r, fill=col)
        p.polygon([(a-.24*r,y+r*.35),(a+.24*r,y+r*.35),(a+.24*r,y+r*.76),
                   (a,y+r*.51),(a-.24*r,y+r*.76)], fill=col)

for i, (text, eng, hue) in enumerate([("一 号 厅","RIDGES",green),("二 号 厅","TIDES",clay),
                                     ("栖 山 美 术 馆","C A N O P Y    C O U R T",ink),("中  庭","COURT",ink)]):
    im = Image.new("RGB",(2048,512),hue)
    p = ImageDraw.Draw(im)
    if i < 2:
        label(p,(400,223),f"0{i+1}",438,paper,"bahnschrift.ttf")
        p.line((777,73,777,438),fill=paper,width=5)
        label(p,(1115,194),text,130)
        label(p,(1115,360),'G A L L E R Y',62,paper,'arialbd.ttf')
        for j in range(7):
            points=[]
            for k in range(600):
                x=1480+k
                y=318+j*38-(1 if i==0 else .47)*max(0,230-abs(k-341)*.94) + sin(k/90+j*.1)*63
                points.append((x,y))
            p.line(points,fill=gold if j==0 else paper,width=6)
    else:
        seal(p,365,270,182,gold)
        label(p,(1240,182),text,148)
        label(p,(1240,366),eng,59,paper,"arialbd.ttf")
    put(i,im)

def mountain(i):
    """Layered landscapes. Astrolabe, relief lines, soft distant ridges and dry brush."""
    w,h=1680,1024
    rg=Random(701+i)
    palettes=[
        ["#efe6ca","#d95b32","#e0aa61","#99b6a0","#517e79","#23666c","#124755","#123342"],
        ["#ffddaa","#fff1c4","#f49f4d","#ec7940","#de4f2d","#ae3b29","#733334","#392f3a"],
        ["#d4e7df","#f8c75d","#90c1c2","#65abae","#397f94","#335671","#1f4059","#142e3f"],
        ["#e8c9a9","#fff6d8","#dc9573","#be5846","#774a4d","#434f59","#224d59","#142d3b"],
        ["#134753","#ecb850","#a6c9ac","#5c9b92","#167477","#194558","#193743","#112839"],
        ["#f1e1c9","#bc4126","#e69959","#da6e45","#468986","#18686d","#154651","#0c3642"],
        ["#f4e3ba","#d54522","#eaba64","#85aa88","#477668","#276568","#214d57","#17313f"],
        ["#f5d294","#fff2d0","#e79853","#d46037","#ab432f","#b0553f","#854135","#552935"]]
    c=palettes[i]
    im=Image.new("RGB",(w,h),c[0])
    p=ImageDraw.Draw(im)
    x,y=([1110,545,830,1225,790,930,455,1035][i],rg.randint(235,400))
    r=rg.randint(142,225)
    p.ellipse((x-r,y-r,x+r,y+r),fill=c[1])
    for a in [r+42,r+56,r+142]:
        p.arc((x-a,y-a,x+a,y+a),101,336,fill=c[1],width=3)
    for k in range(17):
        xx,yy=rg.randint(0,w),rg.randint(40,520)
        p.rounded_rectangle((xx,yy,xx+rg.randint(65,270),yy+rg.randint(3,11)),radius=4,fill=c[1] if i==4 else "#fff2d0")
    for j in range(6):
        phase=rg.uniform(0,9)
        base=365+j*102
        def height(x):
            if i in [1,2,5,7]:
                return base+84*sin(x*.005+phase)+48*sin(x*.008+phase*1.4)+11*cos(x*.018+phase)
            return base + 138*sin(x*.004+phase)+57*sin(x*.007-2*phase)+24*cos(x*.018+phase)+7*sin(x*.048)
        edge=[(k,height(k)+rg.uniform(-3,3)) for k in range(-5,w+7,4)]
        p.polygon(edge+[(w,h),(0,h)],fill=c[j+2])
        if j in [1,3,5]:
            for z in range(1,10 if i%2 else 5):
                a=rg.randint(-150,500)
                p.line([(k,height(k)+10+z*11+z*3*cos(k*.006+phase+z*.1)) for k in range(a,a+940,3)],
                       fill=c[j+1] if j else paper,width=3)
        if i%2==0 and j in [2,4,5]:
            for k in range(210):
                a=rg.randrange(w)
                b=height(a)+7
                d=rg.uniform(9,52)*(1+sin(a*.01))
                p.polygon([(a-d*.14,b+6),(a,b-d),(a+d*.14,b+6)],fill=c[j+2])
    for j in range(7):
        a,b=rg.randint(130,580),rg.randint(115,280)
        p.line([(a-15,b),(a,b+7),(a+12,b-5)],fill=c[6],width=4)
    return im

for i,tile in enumerate([4,5,6,7,12,13,14,15]):
    put(tile,mountain(i))

for i in [0,1]:
    col=["#057661","#ba411c"][i]
    im=Image.new("RGB",(1024,1024),col)
    p=ImageDraw.Draw(im)
    p.rounded_rectangle((16,16,1008,1008),radius=76,outline=paper,width=19)
    p.ellipse((312,60,712,460),outline=paper,width=24)
    p.rounded_rectangle((376,231,648,289),radius=8,fill=paper)
    if i==0:
        p.rounded_rectangle((483,124,541,396),radius=8,fill=paper)
    label(p,(513,640),["加速","减速"][i],306)
    label(p,(509,886),["F A S T E R","S L O W E R"][i],95,paper,'arialbd.ttf')
    put(8+i,im)
    im=Image.new("RGB",(640,1440),[green,clay][i])
    p=ImageDraw.Draw(im)
    label(p,(320,208),f"0{i+1}",343,paper,'bahnschrift.ttf')
    p.line((100,403,540,403),fill=paper,width=6)
    label(p,(320,553),["山 岚","潮 汐"][i],125)
    label(p,(320,727),["R I D G E S","T I D E S"][i],62,paper,'arialbd.ttf')
    for j in range(12):
        p.line([(k,1060+48*j+sin(k*.007+j*.113)*103+sin(k*.012+j*.32)*30) for k in range(640)],fill=gold if j==0 else paper,width=7)
    put(10+i,im)

# A tall companion panel, designed at its displayed ratio.
im=Image.new("RGB",(704,1584),"#183c45")
p=ImageDraw.Draw(im)
p.ellipse((122,176,554,608), fill="#eca54e")
for r in (238,253,273):
    p.arc((338-r,392-r,338+r,392+r),140,326,fill="#f1ce84",width=4)
for j,hue in enumerate(["#f3dbb4","#c5c89c","#83b395","#4b938a","#1d6970","#0d4857","#103a48"]):
    def ridge(k):
        return 570+j*145+140*sin(k*.005+j*2.82)+15*sin(k*.014+j)
    p.polygon([(k,ridge(k)) for k in range(-4,712,4)]+[(710,1700),(-4,1700)],fill=hue)
    for u in range(1,5):
        p.line([(k,ridge(k)+u*12) for k in range(-4,709,4)],fill="#c9d0a9",width=2)
for j in range(4):
    x,y=142+103*j,402-30*j+36*sin(j*2.6)
    p.line([(x-33,y-8),(x,y+6),(x+22,y-17)],fill=ink,width=6)
seal(p,356,1408,67,gold)
put(15,im)

atlas.save(HERE/"Assets/Canopy/Art/Prints.png")
