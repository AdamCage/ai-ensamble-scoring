"""Publish a small offline table for switching between cohorts, models and decision thresholds."""
import json

import pandas as pd

from .classification_atlas import ATLAS,COHORTS,FAMILY,POLICIES
from .prepare import OUT


def build():
    winners={"boost":"boosting_tuned","logit":json.loads((OUT/"ml/metadata.json").read_text())["logit_best_overall"]["model"]}
    values=[]
    labels=dict(FAMILY)
    for family,model in winners.items():
        folder=ATLAS/("supervised_"+family)
        m=pd.read_csv(folder/"metrics.csv")
        r=pd.read_csv(folder/"ranking.csv")
        m=m[(m.model==model)&(m.split==m.cohort)]
        r=r[(r.model==model)&(r.split==r.cohort)]
        m=m.merge(r[["cohort","model","roc_auc","pr_auc_trapezoid","average_precision"]],on=["cohort","model"],validate="many_to_one")
        base="supervised_"+family+"/"
        m=m.assign(form="table",scope="all",coverage=1.0,base=base,table_name="metrics.csv",matrix_name="matrices.csv",
                   pr_img=base+m.cohort+"_pr.png",distribution_img=base+m.cohort+"_probabilities.png")
        values.extend(json.loads(m.to_json(orient="records",double_precision=12)))
    for k,name in {"gemma3":"Gemma 3 4B","gemma4":"Gemma 4 E4B","gpt41mini":"GPT-4.1 mini",
                   "gemini":"Gemini 3.1 Flash-Lite","deepseek":"DeepSeek V4.1 Flash Latest"}.items():
        base="model_"+k+"/"; path=ATLAS/base
        if not (path/"model_metrics.csv").exists():
            continue
        rows=pd.read_csv(path/"model_metrics.csv")
        ms=rows[rows.policy.isin(POLICIES)].copy()
        groups=["cohort","form","scope"]
        keys=["roc_auc","pr_auc_trapezoid","average_precision"]
        ranks=rows.loc[rows.policy.eq("ranking"),[*groups,*keys]]
        if len(ranks):
            ms=ms.drop(columns=keys,errors="ignore").merge(ranks,on=groups,validate="many_to_one")
        imgs=pd.read_csv(path/"reader_images.csv")
        ms=ms.merge(imgs,on=groups,validate="many_to_one")
        ms=ms.assign(family=k,base=base,table_name="model_metrics.csv",matrix_name="matrices.csv",
                     pr_img=base+ms.pr,distribution_img=base+ms.distribution)
        values.extend(json.loads(ms.to_json(orient="records",double_precision=12)))
        labels[k]=name
    no_data=OUT/"system_only/classification_metrics.csv"
    if no_data.exists():
        s=pd.read_csv(no_data)
        mapping={"gemma3_4b":"gemma3","gemma4_e4b":"gemma4","gpt_4_1_mini":"gpt41mini",
                 "gemini_3_1_flash_lite":"gemini","deepseek_v4_1_flash":"deepseek"}
        key="variant" if "variant" in s else "model_key"
        s["family"]=s[key].map(mapping).fillna(s[key])
        s=s[s.family.isin(labels)&s.policy.isin(POLICIES)].copy()
        s=s.assign(form="system",scope="global",model=s.family.map(labels),base="../system_only/",
                   table_name="classification_metrics.csv",matrix_name="classification_matrices.csv",
                   pr_img="system_only/figures/constant_rank.png",distribution_img="system_only/figures/global_status.png")
        values.extend(json.loads(s.to_json(orient="records",double_precision=12)))
    content='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Метрики по выборкам · Тайвань</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f5;color:#182b30;font:16px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 4vw}h1{font:500 clamp(31px,4vw,47px)/1.07 Georgia,serif;letter-spacing:-.03em}
h2{font-size:21px;margin:22px 0 9px}a{color:#006966}form{display:flex;flex-wrap:wrap;gap:14px}
label{display:flex;flex-direction:column;gap:5px;font-size:13px;font-weight:600}select{font:16px "Segoe UI",sans-serif;border:1px solid #b2c2bf;border-radius:4px;padding:8px 10px;background:white}
.context{color:#42585b}.group{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px;margin:5px 0 16px}caption{text-align:left;font-weight:bold;padding:7px 0}
td,th{padding:9px 10px;text-align:right;border:1px solid #dfe7e4;font-variant-numeric:tabular-nums}th{background:#ebf1ef}th:first-child{text-align:left}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}.figs img{width:100%;background:white}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px}.metrics div{background:white;border:1px solid #d6e0dd;border-radius:4px;padding:10px 12px}.metrics b{display:block;font-size:23px}
</style><main><a href="index.html">Атлас графиков</a><h1>Метрики по выборкам</h1>
<form><label>Модель<select id="fam"></select></label><label>Выборка<select id="set"></select></label><label>Формат<select id="form"></select></label><label>Покрытие<select id="scope"></select></label><label>Правило отбора<select id="pol"></select></label></form>
<p id="context" class="context" aria-live="polite"></p><div id="metrics" class="metrics"></div>
<h2>Матрицы ошибок</h2><div class="group" id="cm"></div>
<p>Положительный класс — дефолт. Ошибка I рода (FP) — ложная тревога среди клиентов с y=0. Ошибка II рода (FN) — пропущенный дефолт среди клиентов с y=1.</p>
<div class="figs"><a id="apr"><img id="pr" alt="PR-кривая в выбранной выборке"></a><a id="ah"><img id="hist" alt="Распределение вероятностей по фактическому исходу"></a></div>
<p><a id="raw">Все метрики и варианты порогов в CSV</a> · <a id="ci">Доверительные интервалы</a> · <a id="matrix">Исходные и нормированные матрицы</a></p>
<script>const rows=VALUES,F=FAMILIES,S=SPLITS,P=POLICIES;
const elem=id=>document.getElementById(id),nf=new Intl.NumberFormat("ru-RU",{maximumFractionDigits:0});
const pct=x=>x==null?'—':(100*x).toFixed(1).replace('.',',')+'%',fmt=x=>x==null?'—':x.toFixed(3).replace('.',',');
function options(id,labels,available){const sel=elem(id),old=sel.value;sel.replaceChildren();for(const v of [...new Set(available)])sel.add(new Option(labels[v]||v,v));if(available.includes(old))sel.value=old}
options('fam',F,rows.map(r=>r.family));options('pol',P,Object.keys(P));
function matrix(name,a,b,c,d,formatter){return '<table><caption>'+name+'</caption><tr><th>Факт / прогноз</th><th>0</th><th>1</th></tr><tr><th>y = 0</th><td>'+formatter(a)+'</td><td>'+formatter(b)+'</td></tr><tr><th>y = 1</th><td>'+formatter(c)+'</td><td>'+formatter(d)+'</td></tr></table>'}
function divide(a,b){return b?a/b:null}
function show(){const f=elem('fam').value,field=rows.filter(x=>x.family===f),p=elem('pol').value;
options('set',S,field.map(x=>x.cohort));const s=elem('set').value,ofSet=field.filter(x=>x.cohort===s);
options('form',{table:'Табличный',json:'Профиль клиента · JSON',text:'Профиль клиента · текст',system:'Только system · без данных'},ofSet.map(x=>x.form));const form=elem('form').value,ofForm=ofSet.filter(x=>x.form===form);
options('scope',{all:'Все ID',fallback_all:'Все ID · подстановка при отказе',valid_only:'Валидные ответы модели',global:'Один общий ответ'},ofForm.map(x=>x.scope));
const r=ofForm.find(x=>x.scope===elem('scope').value&&x.policy===p);if(!r)return;
elem('context').textContent=nf.format(r.n)+' карт · '+nf.format(r.events)+' дефолтов ('+pct(r.events/r.n)+') · '+(r.groups!=null?nf.format(r.groups)+' групп · ':'')+'покрытие модели '+pct(r.coverage)+' · '+r.model+(form==='table'?'':' · 50/100 на порядковой шкале риска');
const ms=[['Accuracy',pct(r.accuracy)],['Precision',pct(r.precision)],['Recall',pct(r.recall)],['F1',fmt(r.f1)],['Balanced accuracy',pct(r.balanced_accuracy)],['FPR',pct(r.FPR)],['FNR',pct(r.FNR)],['PR-AUC · трапеции',fmt(r.pr_auc_trapezoid)],['Average precision',fmt(r.average_precision)],['ROC-AUC',fmt(r.roc_auc)]];
elem('metrics').innerHTML=ms.map(([label,value])=>'<div>'+label+'<b>'+value+'</b></div>').join('');
const {TN,FP,FN,TP}=r;elem('cm').innerHTML=TN==null?'Модель не вернула числовую оценку. Матрица ошибок и метрики классификации не определены.':matrix('Количество',TN,FP,FN,TP,x=>nf.format(x))+matrix('По фактическому классу',divide(TN,TN+FP),divide(FP,TN+FP),divide(FN,FN+TP),divide(TP,FN+TP),pct)+matrix('По прогнозу',divide(TN,TN+FN),divide(FP,FP+TP),divide(FN,TN+FN),divide(TP,TP+FP),pct);
for(const [img,anchor,file] of [['pr','apr',r.pr_img],['hist','ah',r.distribution_img]]){elem(img).src=file;elem(anchor).href=file}
elem('pol').options[0].text=form==='table'?'p ≥ 0,50':'Балл ≥ 50 из 100';
elem('raw').href=r.base+r.table_name;elem('ci').hidden=form==='system';elem('ci').href=r.base+'intervals.csv';elem('matrix').href=r.base+r.matrix_name}
for(const id of ['fam','set','form','scope','pol'])elem(id).onchange=show;show()</script></main></html>'''
    for key,v in (("VALUES",values),("FAMILIES",labels),("SPLITS",COHORTS),("POLICIES",POLICIES)):
        content=content.replace(key,json.dumps(v,ensure_ascii=False,allow_nan=False))
    (ATLAS/"metrics_by_split.html").write_text(content,encoding="utf-8")


if __name__=="__main__":
    build()
