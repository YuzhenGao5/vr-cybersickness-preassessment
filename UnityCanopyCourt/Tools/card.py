"""Optional re-authoring of the hidden operator overlay. Unity uses the PNG."""
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(os.environ["WINDIR"]) / "Fonts"
im=Image.new("RGB",(960,1024),"#112f33")
p=ImageDraw.Draw(im)
gold="#f0bc71"
ivory="#fff9e9"
muted="#b8d5ce"
def label(x,y,s,size=29,c=ivory,bold=False):
    f=ImageFont.truetype(str(FONT_DIR/("msyhbd.ttc" if bold else "msyh.ttc")),size)
    p.text((x,y),s,font=f,fill=c,anchor="lm")
for i,h in enumerate([39,56,39]):
    x=41+22*i
    p.rounded_rectangle((x,98-h,x+16,98),8,fill=gold)
label(128,68,"栖山美术馆",43,ivory,True)
label(389,75,"C A N O P Y    C O U R T",22,muted,True)
label(765,70,"Tab  收起",29,gold,True)
p.line((42,133,918,133),fill="#416063",width=2)
label(44,181,"选择起点",31,ivory,True)
label(220,182,"按键或点击，随时切换",25,muted)
presets=["十字回廊","迎墙岔路","尽头画廊","东厅入口","展板旁","西厅入口","庭树","西侧步道","东侧步道","一号厅","二号厅","复位当前起点"]
for i,name in enumerate(presets):
    key=([str(i+1) for i in range(9)]+["0","F2","R"])[i]
    x=42+446*(i%2)
    y=230+79*(i//2)
    p.rounded_rectangle((x,y,x+430,y+66),radius=9,fill="#214346")
    p.rounded_rectangle((x+11,y+8,x+84,y+58),radius=7,fill="#335558")
    p.text((x+47,y+31),key,font=ImageFont.truetype(str(FONT_DIR/"arialbd.ttf"),29),
           fill=gold,anchor="mm")
    label(x+111,y+31,name,29,ivory)
label(44,744,"WASD",27,gold,True)
label(160,744,"行走",27)
label(290,744,"方向键 / 按住鼠标右键",27,gold,True)
label(639,744,"环顾",27)
label(44,800,"Shift / Ctrl",27,gold,True)
label(233,800,"快走 / 慢走",27)
label(459,800,"V",27,gold,True)
label(509,800,"切换地贴并复位",27)
label(44,858,"P",27,gold,True)
label(86,858,"截图",27)
label(219,858,"L",27,gold,True)
label(258,858,"开关记录",27)
label(459,858,"Esc",27,gold,True)
label(535,858,"关闭帮助 / 退出",27)
p.line((42,911,918,911),fill="#416063",width=2)
im.save(Path(__file__).resolve().parents[1]/"Assets/Canopy/Art/Operator.png")
