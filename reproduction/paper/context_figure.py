"""Draw the paired context contrasts as a vector figure. Requires ReportLab."""
import csv
import os
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path.cwd()
W,H = 528,211
C1,C2,INK,GRID,GREY = "#006D6A","#A34618","#172F45","#CCDBE0","#3D5668"
with (HERE/"decomposition.csv").open(encoding="utf-8") as f:
    data={(r["protocol"],r["metric"]):tuple(float(r[k]) for k in ("delta","lo","hi"))
          for r in csv.DictReader(f) if r["comparator"]=="PC" and r["n"]=="25"}
font_folder=Path(os.environ["WINDIR"]) / "Fonts" if "WINDIR" in os.environ else None
if font_folder and all((font_folder / file).is_file() for file in ("arial.ttf", "arialbd.ttf")):
    for k,file in [("reg","arial.ttf"),("bd","arialbd.ttf")]:
        pdfmetrics.registerFont(TTFont(k,str(font_folder/file)))
    fonts=["reg","bd"]
else:
    fonts=["Helvetica","Helvetica-Bold"]
out=HERE
out.mkdir(parents=True,exist_ok=True)
p=canvas.Canvas(str(out/"context_windows.pdf"),pagesize=(W,H),invariant=True)
p.setTitle("Context revisits and pixelation accuracy | Astro-PC minus PC")
p.setAuthor("Astro-PC")
def text(x,y,s,size=8.6,color=INK,bold=False,align="left"):
    p.setFillColor(HexColor(color))
    p.setFont(fonts[int(bold)],size)
    {"center":p.drawCentredString,"right":p.drawRightString,"left":p.drawString}[align](x,H-y,s)

def segment(x,y,x1,y1,color=GRID,weight=.5):
    p.setStrokeColor(HexColor(color))
    p.setLineWidth(weight)
    p.line(x,H-y,x1,H-y1)

def dot(x,y,full):
    p.setFillColor(HexColor(C1 if full else C2))
    if full:
        p.circle(x,H-y,2.7,fill=1,stroke=0)
    else:
        p.rect(x-2.4,H-y-2.4,4.8,4.8,fill=1,stroke=0)

def chart(x0,x1,limits,ticks,cols,keys):
    # Expand the range for local panels whose intervals exceed these ticks.
    values = [v for k in keys for t in ("switch60000", "switch512") for v in data[t,k]]
    if min(values) < limits[0] or max(values) > limits[1]:
        from matplotlib.ticker import MaxNLocator
        ticks = MaxNLocator(nbins=5).tick_values(min(0, min(values)), max(0, max(values)))
        limits = ticks[0], ticks[-1]
    top,bot=54,164
    y=lambda v: bot-(bot-top)*(v-limits[0])/(limits[1]-limits[0])
    for v in ticks:
        segment(x0,y(v),x1,y(v),GREY if v==0 else GRID,.85 if v==0 else .45)
        text(x0-5,y(v)+2.8,f"{v:+.1f}" if v else "0",8.5,GREY,False,"right")
    for x,k in zip(cols,keys):
        for j,t in enumerate(["switch60000","switch512"]):
            mu,lo,hi=data[t,k]
            assert limits[0] <= lo <= mu <= hi <= limits[1]
            color=C2 if j else C1
            X=x+3.45*(2*j-1)
            segment(X,y(lo),X,y(hi),color,1.05)
            for v in (lo,hi):
                segment(X-2.45,y(v),X+2.45,y(v),color,1.05)
            dot(X,y(mu),not j)

text(1,11,"Accuracy difference in percentage points",9.6,INK,True)
text(1,24,"Astro-PC minus PC, mean and 95% paired interval",8.8,GREY)
dot(280,9,True)
text(289,12,"60,000 images  /  1,876 updates per block",8.9,C1,True)
dot(280,22,False)
text(289,25,"512 images  /  16 updates per block",8.9,C2,True)
segment(0,32,W,32)
text(1,46,"A    Accuracy when a context returns",9.9,INK,True)
text(222,46,"B    Accuracy on pixelated digits across three cycles",9.9,INK,True)
segment(211,37,211,H-1)
xs=[53,115,176]
chart(29,201,(-.2,.6),[-.2,0,.2,.4,.6],xs,["return_previous_end","return_before","return_after"])
for x,labels in zip(xs,[("After prior","visit"),("Before","return"),("After","retraining")]):
    for j,label in enumerate(labels):
        text(x,176+10*j,label,8.5,INK,False,"center")
text(114,204,"10 returns per seed",8.4,GREY,True,"center")
blocks=[3,4,5,8,9,10,13,14,15]
xs=[260+96*i+28*j for i in range(3) for j in range(3)]
chart(246,523,(-.4,1.8),[-.4,0,.4,.8,1.2,1.6],xs,[f"pixel_block_{b}" for b in blocks])
for x,b in zip(xs,blocks):
    text(x,176,str(b),8.6,INK,b%5==4,"center")
for i in range(3):
    x=xs[i*3+1]
    segment(x-38,181,x+38,181,GREY,.6)
    text(x,192,"Cycle "+str(i+1),8.6,INK,True,"center")
text(384,205,"Block number  /  bold marks training on pixelation",8.4,GREY,False,"center")
p.showPage()
p.save()
