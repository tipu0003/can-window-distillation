"""Draw five vector schematics directly from the study design at article scale."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon
from matplotlib.lines import Line2D

INK='#162D3D'; MUT='#455965'; LINE='#B8C6CA'; TEAL='#086C73'; BLUE='#31578C'
AMBER='#A05216'; PURPLE='#694C82'; PALE='#E7F1F0'; SKY='#EAF0F8'; SAND='#F7EDE2'
LILA='#F0EAF5'; WHITE='#FFFFFF'; GREY='#F1F4F3'; WIDTH=454
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
class Drawing:
    def __init__(self,h):
        self.h=h
        self.f=plt.figure(figsize=(WIDTH/72,h/72),dpi=144,facecolor='white')
        self.a=self.f.add_axes([0,0,1,1],xlim=(0,WIDTH),ylim=(h,0))
        self.a.axis('off'); self.labels=[]
    def text(self,x,y,s,size=9,color=INK,bold=False,align='left',width=None):
        obj=self.a.text(x,y,s,ha=align,va='center',fontsize=size,color=color,
                        fontweight='bold' if bold else 'normal',linespacing=1.3)
        self.labels.append((obj,width))
    def line(self,x1,y1,x2,y2,c=LINE,lw=.8,ls='-'):
        self.a.plot([x1,x2],[y1,y2],c=c,lw=lw,ls=ls,solid_capstyle='round')
    def arrow(self,x1,y1,x2,y2,c=MUT):
        self.a.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=1.05,color=c,mutation_scale=9,shrinkA=0,shrinkB=0))
    def rect(self,x,y,w,h,fill=GREY,edge='none',r=0):
        if r:
            p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',lw=.8,facecolor=fill,edgecolor=edge)
        else:p=Rectangle((x,y),w,h,lw=.7,facecolor=fill,edgecolor=edge)
        self.a.add_patch(p)
    def circle(self,x,y,rad,fill,edge='none'):
        self.a.add_patch(plt.Circle((x,y),rad,lw=.8,facecolor=fill,edgecolor=edge))
    def block(self,x,y,w,h,head,body,fill=SKY,edge=BLUE):
        self.rect(x,y,w,h,fill,edge,3)
        self.text(x+w/2,y+h/2-7,head,9.7,edge,True,'center',w-7)
        self.text(x+w/2,y+h/2+7,body,8.6,INK,False,'center',w-6)
    def panel(self,x,y,letter,title):
        self.rect(x,y-7,14,14,INK,r=2)
        self.text(x+7,y,letter,9.5,WHITE,True,'center')
        self.text(x+21,y,title,11.2,INK,True)
    def end(self,out):
        self.f.canvas.draw();render=self.f.canvas.get_renderer()
        boxes=[]
        for obj,width in self.labels:
            b=obj.get_window_extent(render).transformed(self.a.transData.inverted())
            xs=sorted([b.x0,b.x1]);ys=sorted([b.y0,b.y1])
            assert xs[0]>=-.3 and xs[1]<=WIDTH+.3 and ys[0]>=-.3 and ys[1]<=self.h+.3,(out,obj.get_text(),xs,ys)
            if width is not None:assert xs[1]-xs[0]<width+.4,(out,obj.get_text(),xs[1]-xs[0],width)
            for prev,(x0,y0,x1,y1) in boxes:
                if min(x1,xs[1])-max(x0,xs[0])>1 and min(y1,ys[1])-max(y0,ys[0])>1.5:
                    raise ValueError(f'Text collision in {out}: {prev} / {obj.get_text()}')
            boxes.append((obj.get_text(),(xs[0],ys[0],xs[1],ys[1])))
        self.f.savefig(out,metadata={'Creator':'Study schematics','CreationDate':None,'ModDate':None});plt.close(self.f)

def cohort(out):
    s=Drawing(267)
    s.panel(2,11,'a','Where each cohort separates development from testing')
    s.text(4,36,'Traffic source',9,bold=True);s.text(116,36,'Benign source and partition',9,bold=True)
    s.text(331,36,'Scenario evidence',9,bold=True)
    def strip(y,parts,annotation):
        x=116
        for width,role,fill,edge,gap in parts:
            x+=gap
            s.rect(x,y-4,width,17,fill,edge,1)
            s.text(x+width/2,y+4.5,role,8.6,edge,True,'center',width-2)
            x+=width
        s.text(116,y+24,annotation,8.6,MUT,width=207)
    for i,(name,unit,one,two) in enumerate([
        ('CICIoV2024','CAN frames','5 pure scenarios','and mixtures'),
        ('CICIoT2023','IP feature records','33 pure scenarios','and mixtures'),
        ('UNSW-NB15','IP flows','9 categories and','release-order blocks'),
        ('HCRL','CAN frames','4 timestamped','mixed recordings')]):
        y=54+40*i;s.line(3,y-8,451,y-8,'#DCE4E5',.55)
        s.text(4,y+2,name,9.6,bold=True);s.text(4,y+18,unit,8.6,MUT)
        s.text(331,y+2,one,8.6,width=119);s.text(331,y+18,two,8.6,width=119)
    strip(54,[(97,'Fit + validation',PALE,TEAL,0),(49,'Cal.',SAND,AMBER,0),(49,'Test',SKY,BLUE,0)],'One benign file, ordered row regions')
    strip(94,[(43,'Fit',PALE,TEAL,0),(43,'Valid.',LILA,PURPLE,8),(43,'Cal.',SAND,AMBER,8),(43,'Test',SKY,BLUE,8)],'Four distinct benign files')
    strip(134,[(76,'Fit',PALE,TEAL,0),(30,'Valid.',LILA,PURPLE,0),(45,'Cal.',SAND,AMBER,0),(35,'Test',SKY,BLUE,9)],'Provider training and test partitions')
    strip(174,[(59,'Fit',PALE,TEAL,0),(27,'V',LILA,PURPLE,0),(38,'Cal.',SAND,AMBER,0),(71,'Test',SKY,BLUE,0)],'Ordered windows from the normal drive')
    s.line(3,211,451,211)
    s.panel(2,227,'b','Benign development budget per dataset')
    for x,count,label in [(4,'384','fit the detector'),(152,'128','guide the controller'),(305,'256','calibrate the alert')]:
        s.text(x,254,count,14,TEAL,True);s.text(x+38,254,label,9,MUT)
    s.end(out)

def windows(out):
    s=Drawing(222);s.panel(2,12,'a','Controlled placement in a 64-frame vehicle window')
    s.text(3,36,'Benign background',9,TEAL,True);s.text(3,62,'Three replacements',9,AMBER,True)
    for y,selected in [(36,set()),(62,{9,31,50})]:
        for j in range(64):
            x=122+j*5.05;v=AMBER if j in selected else '#99BDBB'
            s.rect(x,y-6,4.2,12,v)
    s.text(122,84,'Frame 1',8.6,MUT);s.text(444,84,'64',8.6,MUT,align='right')
    s.line(3,101,450,101)
    s.panel(2,118,'b','Elapsed time in a timestamped recording')
    for i in range(5):
        x=28+i*80;s.rect(x,143,79,22,SKY if i%2==0 else GREY,LINE)
        s.text(x+39.5,154,f'Window {i+1}',8.7,BLUE,align='center')
    for x in [89,96,106,113,117,129,138,150]:s.line(x,169,x,177,AMBER,2.1)
    s.line(28,178,429,178,MUT,.85)
    s.line(89,179,89,198,AMBER,1);s.line(188,165,188,199,TEAL,1.05,ls='--')
    s.line(89,195,188,195,INK);s.line(188,192,188,198,INK)
    s.text(89,211,'First flagged frame',8.6,AMBER,align='center');s.text(198,195,'First alert at a window end',8.9,TEAL,True)
    s.end(out)

def architecture(out):
    s=Drawing(251);s.panel(2,12,'a','Teacher with three parallel experts')
    s.block(4,65,78,38,'Projection','64 features',PALE,TEAL)
    for y,title,body in [(31,'Local convolution','dilations 1, 2, 4'),(72,'Diagonal recurrence','24 states per block'),(113,'Latent graph','8 nodes, 3 neighbours')]:
        s.block(109,y,130,34,title,body,SKY,BLUE)
        s.line(94,84,94,y+17,MUT);s.arrow(94,y+17,106,y+17)
        s.line(241,y+17,253,y+17,MUT);s.line(253,y+17,253,84,MUT)
    s.line(82,84,94,84,MUT);s.arrow(253,84,265,84)
    s.block(269,65,87,38,'Top-2 fusion','per record',LILA,PURPLE);s.arrow(358,84,371,84)
    s.block(374,65,76,38,'Score head','mean over W',PALE,TEAL)
    s.text(270,126,'All experts execute.',8.8,MUT);s.text(270,140,'Two receive nonzero weight.',8.8,MUT)
    s.line(3,160,451,160)
    s.panel(2,178,'b','Student with a single sequence path')
    stages=[(4,69,'Adapter','width 24'),(88,94,'Conv. + state','dilation 1, state 8'),(197,95,'Conv. + lift','dilation 2, 24 → 32'),(307,76,'State + MLP','12 states'),(398,52,'Score','mean')]
    for i,(x,w,title,body) in enumerate(stages):
        s.block(x,199,w,38,title,body,PALE,TEAL)
        if i<len(stages)-1:s.arrow(x+w+1,218,stages[i+1][0]-2,218)
    s.end(out)

def controller(out):
    s=Drawing(250);s.text(3,12,'Five per-window training signals',11.2,INK,True)
    for i,(title,detail) in enumerate([('Score','position KL'),('Transport','token cost'),('Graph','node affinity'),('Moments','mean + log var.'),('Ordering','swap hinge')]):
        x=4+i*90;s.rect(x,31,85,36,SKY if i<4 else SAND,BLUE if i<4 else AMBER,2)
        s.text(x+42.5,42,title,9.7,INK,True,'center',80);s.text(x+42.5,56,detail,8.6,MUT,align='center',width=80)
    s.text(3,87,'Gradient agreement',9.3,BLUE,True)
    s.text(126,87,'+ teacher variance, disagreement, difficulty and training progress',8.6,MUT,width=322)
    s.arrow(227,96,227,109);s.rect(78,111,300,25,LILA,PURPLE,2)
    s.text(228,124,'Shared controller → softmax over five view weights',9.4,PURPLE,True,'center',292)
    s.line(227,136,227,148,MUT);s.line(111,148,341,148,MUT);s.arrow(111,148,111,161);s.arrow(341,148,341,161)
    for x,title,one,two,three,fill,color in [(3,'Virtual adapter step','One inner gradient step','Benign validation loss','Update controller parameters',LILA,PURPLE),
                      (233,'Student update','Detach the same five weights','Self-loss + weighted transfer','Update student parameters',PALE,TEAL)]:
        s.rect(x,164,217,80,fill,'none',4);s.text(x+11,177,title,10.4,color,True)
        s.line(x+11,186,x+205,186,color,.6)
        s.text(x+11,198,one,8.9);s.text(x+11,214,two,8.9);s.text(x+11,231,three,8.9,color,True)
    s.end(out)

def transfer(out):
    s=Drawing(209);s.text(3,12,'Which parts of the detector use target-vehicle data?',11.2,INK,True)
    columns=[(149,83,'Input scaling'),(237,97,'Model weights'),(339,111,'Alert threshold')]
    for x,w,v in columns:s.text(x+w/2,39,v,9.2,INK,True,'center',w)
    for i,(title,sub,items) in enumerate([
        ('Source only','0 target windows',[('Source',0),('Source',0),('Source',0)]),
        ('Recalibration','256 benign for cutoff',[('Source',0),('Source',0),('Target',1)]),
        ('Adapter fitting','4–384 benign for fitting',[('Source',0),('Adapter only',2),('Target',1)]),
        ('Target-only fit','384 benign for fitting',[('Target',1),('All on target',1),('Target',1)])]):
        y=63+i*36;s.text(4,y,title,9.8,INK,True);s.text(4,y+14,sub,8.6,MUT)
        for (x,w,_),(v,k) in zip(columns,items):
            fill,edge=[(SKY,BLUE),(PALE,TEAL),(SAND,AMBER)][k];s.rect(x,y-4,w,22,fill,edge,2)
            s.text(x+w/2,y+7,v,9,edge,True,'center',w-6)
    s.text(4,199,'Both directions use the same identifier and eight payload-byte channels.',9,MUT)
    s.end(out)

def draw_all(dest):
    for name,fn in [('cohorts',cohort),('windows',windows),('architecture',architecture),('controller_design',controller),('transfer_design',transfer)]:
        fn(Path(dest)/('fig_'+name+'.pdf'))
if __name__=='__main__':
    import sys
    draw_all(sys.argv[1])
