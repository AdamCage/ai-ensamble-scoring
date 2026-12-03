"""Pillow scenes drawn against the evidence files, in project-relative coordinates."""

import csv
import math
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

W, H = 1920, 1080
INK, FAINT, GRID, BG = "#eef0f3", "#aab7c8", "#303d50", "#111923"
CYAN, ORANGE, GREEN, RED = "#66e4df", "#ffb778", "#acd891", "#ff8893"
BASE = Path(__file__).resolve().parent
DATA = BASE.parents[1] / "public/cold-start"


@lru_cache
def font(size, bold=False):
    windows = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    names = [windows / ("segoeuib.ttf" if bold else "segoeui.ttf"),
             Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")]
    for filename in names:
        if filename.exists():
            return ImageFont.truetype(str(filename), size)
    raise RuntimeError("Install Segoe UI or DejaVu Sans")


@lru_cache
def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def smooth(x):
    x = max(0, min(1, x))
    return x*x*(3-2*x)


def number(x, digits=3):
    return f"{float(x):.{digits}f}".replace(".", ",").replace("-", "−")


@lru_cache
def board_image(art=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for x in range(0,W,64):
        d.line((x,0,x,H), fill="#17212d")
    for y in range(0,H,64):
        d.line((0,y,W,y), fill="#17212d")
    if art:
        for suffix in (".png", ".jpg", ".jpeg", ".webp"):
            path = BASE / "assets" / f"art-{art}{suffix}"
            if path.is_file():
                with Image.open(path) as source:
                    plate = ImageOps.fit(source.convert("RGB"), (W,H), Image.Resampling.LANCZOS)
                alpha = Image.new("L",(W,1))
                floor = 170 if art == "term" else 14
                alpha.putdata([round(floor+(245-floor)*(1-smooth((x-650)/930))) for x in range(W)])
                return Image.composite(im, plate, alpha.resize((W,H)))
    return im


class Board:
    def __init__(self, image):
        self.image = image
        self.d = ImageDraw.Draw(image)

    def text(self, x, y, value, size=34, color=INK, bold=False, anchor="lt"):
        for i, line in enumerate(value.splitlines()):
            self.d.text((x,y+i*round(size*1.20)),line,font=font(size,bold),fill=color,anchor=anchor)

    def line(self, points, color=GRID, width=2):
        self.d.line(points,fill=color,width=width,joint="curve")

    def dash(self, a, b, y, color=GRID):
        for x in range(round(a),round(b),22):
            self.line([(x,y),(min(x+13,b),y)],color)

    def dot(self,x,y,r,c):
        self.d.ellipse((x-r,y-r,x+r,y+r),fill=c)

    def head(self, kicker, title, subtitle):
        self.text(102,76,kicker,26,CYAN,True)
        self.text(98,126,title,68,INK,True)
        self.text(104,220,subtitle,31,FAINT)
        self.line([(104,276),(1816,276)])

    def foot(self, source):
        self.line([(104,962),(1816,962)])
        self.text(104,982,source,23,FAINT)


def stages(ch, sec, count=4):
    """Each narration line introduces a new visual beat with a short eased entrance."""
    lines=ch.get("lines",[])
    a,z=ch["start_sec"],ch["end_sec"]
    return [smooth((sec-(lines[i]["start_sec"] if i<len(lines) else a+(z-a)*i/count))/.65)
            for i in range(count)]


def bookend(b, p, beats, ending):
    cx,cy=1470,558
    for i,r in enumerate((165,238,324)):
        for j in range(8):
            a=j*45+p*31
            b.d.arc((cx-r,cy-r,cx+r,cy+r),a,a+19,fill=("#41636b","#365262","#34475a")[i],width=2)
        a=p*2+.8*i
        b.dot(cx+r*math.cos(a),cy+r*math.sin(a),5,(CYAN,ORANGE,GREEN)[i])
    if ending:
        b.text(104,105,"ТРИ ВОПРОСА К ИСТОРИИ",28,CYAN,True)
        b.text(100,245,"Что банк знал\nв день прогноза?",91,INK,True)
        b.text(106,520,"Сколько размеченных кредитов?",39,FAINT)
        if beats[1]>0:
            b.text(106,605,"Сколько среди них событий?",39,ORANGE)
        if beats[2]>0:
            b.text(106,690,"Какие признаки уже наблюдались?",39,CYAN,True)
        b.foot("Открытый код · прогнозы по ID · независимый повторный расчёт")
    else:
        b.text(104,105,"ИССЛЕДОВАНИЕ КРЕДИТНОГО РИСКА",28,CYAN,True)
        b.text(98,230,"Сколько исходов\nнужно модели?",100,INK,True)
        if beats[1]>0:
            b.text(104,548,"Кредитный риск при холодном старте",44,FAINT)
        if beats[2]>0:
            b.text(106,685,"Готовая оценка риска   /   Первые местные исходы",33,CYAN)
        if beats[3]>0:
            b.text(106,842,"Тайвань   ·   Южная Германия   ·   США",27,INK,True)


def pairs(b, p, k):
    b.head("КАК ЧИТАТЬ МЕТРИКУ","Проверка на двух картах","Одна карта с событием, другая без него. Оценки рассчитаны заранее.")
    scores=[(.15,0),(.25,0),(.43,1),(.50,0),(.62,1),(.76,0),(.85,1),(.92,1)]
    x=lambda score: 183+1100*score
    y=617
    b.line([(183,y),(1300,y)],FAINT,3)
    b.line([(1284,y-10),(1300,y),(1284,y+10)],FAINT,3)
    b.text(183,691,"ниже риск",25,FAINT)
    b.text(1299,691,"выше риск",25,FAINT,anchor="rt")
    for i,(u,event) in enumerate(scores):
        a=(k[0] if i in (1,2) else k[2])
        if a>0:
            yy=y+(-74 if event else 74)*a
            b.line([(x(u),y),(x(u),yy)])
            b.dot(x(u),yy,14,ORANGE if event else CYAN)
    if k[1]>0:
        selected=(2,1,True) if k[2]<.6 else [(2,5,False),(6,3,True),(4,3,True)][int(p*12)%3]
        a,z,correct=selected
        xa,xz=x(scores[a][0]),x(scores[z][0])
        for xx,yy in ((xa,y-74),(xz,y+74)):
            b.line([(xx,415),(xx,yy)],GRID,3)
        color=GREEN if correct else RED
        b.line([(min(xa,xz),415),(max(xa,xz),415)],color,4)
        b.text((xa+xz)/2,380,"Порядок верен" if correct else "Порядок обратный",31,color,True,"mb")
    b.dot(1430,531,9,ORANGE)
    b.text(1454,517,"событие",29,ORANGE)
    b.dot(1430,593,9,CYAN)
    b.text(1454,579,"без события",29,CYAN)
    if k[2]>0:
        b.text(1417,345,"ROC-AUC",62,INK,True)
        b.text(1417,429,"Доля верных пар",34,FAINT)
    if k[3]>0:
        b.text(1417,720,"0,5  случайный порядок\n1,0  идеальный порядок",29,INK,True)
    b.foot("Схематические данные · при равных оценках пара получает половину балла")


def calibration(b,k):
    b.head("ДВЕ ЗАДАЧИ СКОРИНГА","Порядок и шкала","Монотонная поправка меняет вероятности, сохраняя ранги.")
    x0,x1=146,1219
    ys=(438,733)
    for y in ys:
        b.line([(x0,y),(x1,y)],FAINT,3)
        for i in range(6):
            x=x0+(x1-x0)*i/5
            b.line([(x,y-9),(x,y+9)],FAINT)
            b.text(x,y+37,f"{i*20}%",24,FAINT,anchor="mt")
    b.text(x0,351,"Исходная шкала",31,FAINT,True)
    b.text(x0,819,"После поправки · схематический пример",31,FAINT,True)
    a=(.16,.37,.55,.82)
    z=(.08,.19,.32,.60)
    for i,(old,new) in enumerate(zip(a,z)):
        c=(CYAN,GREEN,ORANGE,RED)[i]
        x=x0+(x1-x0)*old
        end=x0+(x1-x0)*(old+(new-old)*k[1])
        b.dot(x,ys[0],13,c)
        b.line([(x,ys[0]+18),(end,ys[1]-18)],GRID,3)
        b.dot(end,ys[1],13,c)
    if k[2]>0:
        b.text(1332,370,"ТАЙВАНЬ · 100 МЕТОК",26,CYAN,True)
        b.text(1328,450,"0,784 → 0,545",66,INK,True)
        b.text(1332,551,"Log loss  ↓",43,CYAN,True)
        b.text(1332,630,"Среднее по 20 случайным\nисториям на одном тесте",27,FAINT)
    if k[3]>0:
        b.text(1332,751,"Δ −0,239 · 95% ДИ\n[−0,281; −0,196]",31,INK,True)
    b.foot("Левая шкала объясняет механизм · справа реальные результаты для 1 000 тестовых карт")


def axes(b,x,y,w,h,lo,hi,ticks):
    yp=lambda q:y+h-h*(q-lo)/(hi-lo)
    for t in ticks:
        yy=yp(t)
        b.line([(x,yy),(x+w,yy)])
        b.text(x-20,yy,number(t,2),24,FAINT,anchor="rm")
    b.line([(x,y),(x,y+h),(x+w,y+h)],FAINT,2)
    b.text(x,y-54,"ROC-AUC",25,FAINT)
    return yp


def learning(b,k,german,threshold):
    x,y,w,h=188,379,1110,407
    if german:
        b.head("ЮЖНАЯ ГЕРМАНИЯ","Другой банк, другая кривая","Выданные кредиты · 400 наблюдений, 120 плохих исходов")
        data=rows("external/curve.csv")
        grid=(25,50,100,200,400,600)
        models=(("lr","Логит",ORANGE),("tabicl","TabICLv2",CYAN))
        ref=next(float(r["auc"]) for r in data if r["model"]=="rule")
        yp=axes(b,x,y,w,h,.50,.73,[.50,.55,.60,.65,.70])
        shown=1 if k[1]<.5 else 2 if k[2]<.2 else 6
    else:
        b.head("ТАЙВАНЬ","Когда локальная история помогает","Один тест · 1 000 карт, 246 дефолтов")
        data=rows("learning/metrics.csv")
        grid=(25,50,100,250,500,1000)
        models=(("logistic","Логит",ORANGE),("lightgbm","LightGBM",CYAN))
        ref=next(float(r["estimate"]) for r in data if r["n"]=="0" and r["metric"]=="roc_auc")
        yp=axes(b,x,y,w,h,.58,.85,[.60,.65,.70,.75,.80,.85])
        shown=1 if k[1]<.2 else 3 if k[2]<.2 else 4 if not threshold else 5 if k[3]<.2 else 6
    xp=lambda i:x+42+i*(w-86)/(len(grid)-1)
    b.dash(x,x+w,yp(ref),GREEN)
    b.text(x+13,yp(ref)-13,"Правило, 0 меток" if german else "T‑Decision, 0 меток",23,GREEN,anchor="lb")
    for i,n in enumerate(grid):
        b.text(xp(i),y+h+34,f"{n:,}".replace(","," "),25,FAINT,anchor="mt")
    b.text(x+w/2,y+h+88,"Локальные метки · измеренные бюджеты",26,FAINT,anchor="mt")
    for j,(model,label,color) in enumerate(models):
        pts=[]
        for i,n in enumerate(grid[:shown]):
            r=next(r for r in data if r["model"]==model and
                   ((r["feature_set"]=="common" and r["budget"]==str(n)) if german
                    else (r["metric"]=="roc_auc" and r["n"]==str(n))))
            xx=xp(i)+(j*14-7)
            lo,hi=yp(float(r["lo"])),yp(float(r["hi"]))
            pts.append((xx,yp(float(r["auc"] if german else r["estimate"]))))
            b.line([(xx,lo),(xx,hi)],color)
            b.line([(xx-6,lo),(xx+6,lo)],color)
            b.line([(xx-6,hi),(xx+6,hi)],color)
        if len(pts)>1:
            b.line(pts,color,5)
        for xx,yy in pts:
            b.dot(xx,yy,8,color)
        b.dot(1397,362+j*47,7,color)
        b.text(1417,348+j*47,label,29,color,True)
    if german:
        if k[1]>0:
            b.text(1390,484,"Те же кредиты и\nтри общих признака",32,FAINT)
        if k[2]>0:
            b.text(1390,605,"600 МЕТОК",23,CYAN,True)
            b.text(1387,651,"+0,026",61,INK,True)
            b.text(1390,734,"TabICLv2 − логит\n95% ДИ [+0,001; +0,051]",27,FAINT)
        if k[3]>0:
            b.text(1390,841,"В выборке повышена\nдоля плохих исходов",26,ORANGE)
    else:
        crossover(b,shown)
    b.foot("На графике поточечные 95% интервалы ROC-AUC" + ("   ·   Единый горизонт события не опубликован" if german else "   ·   Эта когорта уже изучалась"))


def crossover(b,shown):
    data={int(d["n"]):d for d in rows("learning/crossover.csv") if d["model"]=="lightgbm"}
    b.text(1387,462,"LightGBM − T‑Decision",28,INK,True)
    xp=lambda q: 1378+(q+.05)/.16*428
    b.line([(xp(0),526),(xp(0),852)],FAINT,2)
    b.line([(xp(.02),526),(xp(.02),852)],GREEN,2)
    b.text(xp(0)-12,518,"0",20,FAINT,anchor="rb")
    b.text(xp(.02)+12,518,"+0,02",20,GREEN,anchor="lb")
    if shown==1:
        b.text(1387,603,"При 25 метках\nT‑Decision впереди",29,FAINT)
        return
    for i,n in enumerate((100,250,500)[:shown-2]):
        d=data[n]
        y=608+i*112
        point=float(d["delta_auc_vs_fm"])
        lo,hi=(float(d[k]) for k in ("band_lo","band_hi"))
        b.text(1378,y-39,f"{n}   ·   +{number(point)}",23,INK,True)
        b.line([(xp(lo),y),(xp(hi),y)],CYAN,4)
        b.line([(xp(lo),y-8),(xp(lo),y+8)],CYAN)
        b.line([(xp(hi),y-8),(xp(hi),y+8)],CYAN)
        b.dot(xp(point),y,8,CYAN)
    b.text(1385,878,"Совместная 95% полоса",24,FAINT)


def term(b,k):
    b.head("США · SBA 7(a)","Что банк знал в день выдачи?","Тест · 3 000 более поздних розничных кредитов, 66 списаний за 36 месяцев")
    data={r["run"]:r for r in rows("oot/audit/metrics.csv")}
    xp=lambda q:112+(q-.50)/.47*1010
    for i,(run,label,c) in enumerate((("tabicl_full","Полный набор",ORANGE),("tabicl_no_term","Без срока кредита",CYAN))):
        a=k[i+1]
        if a<=0:
            continue
        yy=482+i*212
        r=data[run]
        est,lo,hi=map(float,(r["auc"],r["auc_lo"],r["auc_hi"]))
        b.text(111,yy-96,label,34,INK,True)
        end=112+(xp(est)-112)*a
        b.line([(112,yy),(end,yy)],c,13)
        if a>.78:
            b.line([(xp(lo),yy),(xp(hi),yy)],INK,3)
            b.dot(xp(est),yy,13,c)
            b.text(xp(est),yy-37,number(est),43,c,True,"mb")
    b.line([(112,795),(xp(.97),795)],FAINT)
    for q in [.50,.60,.70,.80,.90]:
        b.text(xp(q),827,number(q,2),25,FAINT,anchor="mt")
    b.text(111,892,"ROC-AUC   ·   95% интервалы",25,FAINT)
    b.text(1258,358,"1 000 / 13",49,INK,True)
    b.text(1258,428,"Кредиты / списания\nв исходной истории",28,FAINT)
    if k[2]>0:
        b.text(1258,573,"−0,188",70,CYAN,True)
        b.text(1261,666,"95% парный ДИ\n[−0,232; −0,144]",32,INK)
    if k[3]>0:
        b.text(1261,791,"Дата значения срока\nв выгрузке неизвестна",30,ORANGE,True)
    b.foot("Разведочный аудит позднего административного снимка · срок допустимо менять при обслуживании")


def replication(b,k):
    b.head("НОВАЯ ВРЕМЕННАЯ ПРОВЕРКА","Сначала протокол, затем исходы",
           "SBA · 7 000 кредитов 2020–2022 годов · 93 списания за 36 месяцев с выдачи")
    labels=("Протокол","Заморозка прогнозов","Раскрытие исходов","Повторный расчёт")
    b.line([(233,409),(1650,409)],GRID,5)
    for i,label in enumerate(labels):
        x=233+i*472
        active=k[1]> i/5 or i==0
        b.dot(x,409,13,CYAN if active else GRID)
        b.text(x,452,label,26,INK if active else FAINT,True,"mt")
    if k[1]<=0:
        b.text(113,566,"Четыре поля одобрения",48,INK,True)
        b.text(115,656,"Сумма · доля гарантии · начальная ставка · способ предоставления",34,CYAN)
    if k[2]>0:
        data={d["model"]:float(d["auc"]) for d in rows("replication/metrics.csv")
              if d["domain"]=="source" and d["view"]=="restricted"}
        xp=lambda q:411+(q-.70)/.12*628
        for i,(model,label,c) in enumerate((("lr","Логит",ORANGE),("tabicl","TabICLv2",CYAN),("lightgbm","LightGBM",GREEN))):
            if i==0 and k[3]<=0:
                continue
            yy=602+i*89
            b.text(112,yy,label,32,c,True,"lm")
            b.line([(411,yy),(1040,yy)],GRID,3)
            b.dot(xp(data[model]),yy,12,c)
            b.text(xp(data[model])+26,yy,number(data[model]),34,c,True,"lm")
        b.text(411,886,"ROC-AUC  ·  общие входы и истории",27,FAINT)
        b.text(1201,571,"+0,0186",70,INK,True)
        b.text(1204,668,"TabICLv2 − LightGBM\n95% парный ДИ [+0,0039; +0,0340]",28,FAINT)
        if k[3]>0:
            b.text(1204,813,"Логит: наивысший ROC-AUC",29,ORANGE,True)
    b.foot("EpistemeOS · ключи тестовых заёмщиков отсутствовали в старом файле SBA")


def draw_frame(chapter, sec):
    p=(sec-chapter["start_sec"])/(chapter["end_sec"]-chapter["start_sec"])
    scene=int(chapter["id"][:2])
    art={1:"intro",6:"term",8:"outro"}.get(scene)
    b=Board(board_image(art).copy())
    k=stages(chapter,sec,3 if scene==8 else 4)
    if scene in (1,8):
        bookend(b,p,k,scene==8)
    elif scene==2:
        pairs(b,p,k)
    elif scene==3:
        calibration(b,k)
    elif scene in (4,5):
        lines=chapter.get("lines", [])
        threshold=k[2]>.95
        if scene==4 and len(lines)>2:
            line=lines[2]
            phrase=line["text"].find("При пятистах")
            if phrase>=0:
                timestamp=line["start_sec"]+(line["end_sec"]-line["start_sec"])*phrase/len(line["text"])
                threshold=sec>=timestamp
        learning(b,k,scene==5,threshold)
    elif scene==6:
        term(b,k)
    elif scene==7:
        replication(b,k)
    else:
        raise ValueError(f"Unknown chapter: {chapter['id']}")
    b.line([(104,1031),(1817,1031)],GRID,2)
    b.line([(104,1031),(104+1713*max(0,min(1,p)),1031)],CYAN,3)
    return b.image
