"""Rebuild the offline image gallery from the actual plot and source-table catalogs."""
import csv
import html
from pathlib import Path
from urllib.parse import quote

from .prepare import OUT

ATLAS=OUT/"atlas"
SHELVES={"system_only":"Только системный промпт","format_hypotheses":"Прямые форматы ответа","score_resolution":"Дискретизация балла","deepseek":"Ансамбли с DeepSeek","performance":"Итоговые метрики","shap":"SHAP","features":"Признаки","ml":"Обучение",
         "supervised_boost":"Бустинг","supervised_logit":"Логрег",
         "model_gemma3":"Gemma 3","model_gemma4":"Gemma 4","model_gpt41mini":"GPT-4.1 mini","model_gemini":"Gemini",
         "model_deepseek":"DeepSeek V4.1 Flash","llm":"Форматы и расходы LLM","cohorts":"Выборки"}


def build():
    rows=[]
    cards=[]
    for folder,label in SHELVES.items():
        catalog=ATLAS/folder/"catalog.csv"
        if not catalog.is_file():
            continue
        with catalog.open(encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                image=catalog.parent/row["file"]
                data=catalog.parent/row["data"]
                if not image.is_file() or not data.is_file():
                    raise ValueError(f"{catalog}: missing image or data for {row['title']}")
                rows.append(dict(shelf=label,section=row["section"],title=row["title"],
                                 file=image.relative_to(ATLAS).as_posix(),data=data.relative_to(ATLAS).as_posix(),
                                 description=row["description"]))
    if not rows:
        raise ValueError("No plot catalog available")
    esc=html.escape
    for row in rows:
        href=quote(row["file"],safe="/.:-_")
        src=quote(row["data"],safe="/.:-_")
        suffix=Path(row["file"]).suffix.lower()
        art=(f'<img src="{href}" loading="lazy" alt="{esc(row["title"])}">' if suffix in (".png",".jpg",".webp",".svg")
             else '<span class="interactive">Открыть интерактивный график ↗</span>')
        cards.append(f'''<article data-group="{esc(row['shelf'])}">
          <a class="art" href="{href}">{art}</a><div class="detail"><small>{esc(row["section"])}</small>
          <h2><a href="{href}">{esc(row["title"])}</a></h2><p>{esc(row["description"])}</p>
          <a class="data" href="{src}">Данные графика ↗</a></div></article>''')
    buttons=['<button type="button" data-filter="" aria-pressed="true">Все</button>']
    names={r["shelf"] for r in rows}
    for label in SHELVES.values():
        if label in names:
            count=sum(r["shelf"]==label for r in rows)
            buttons.append(f'<button type="button" data-filter="{label}" aria-pressed="false">{label} · {count}</button>')
    doc='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Атлас кредитного риска · Тайвань</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f5;color:#182b30;font:16px/1.5 "Segoe UI",Arial,sans-serif}
header,main{max-width:1550px;margin:auto;padding:36px 5%}header{padding-bottom:18px}h1{font:500 clamp(32px,4vw,60px)/1.07 Georgia,serif;letter-spacing:-.04em;margin:19px 0 12px}
header>p{margin:0;color:#465c60}header>a,.data{color:#006766;text-underline-offset:3px}nav{display:flex;gap:7px;flex-wrap:wrap;margin:22px 0 12px}
button,input{font:inherit}button{color:#304c51;cursor:pointer;background:white;border:1px solid #becdc9;padding:5px 13px;border-radius:20px}
button[aria-pressed=true]{background:#184e4c;color:white;border-color:#184e4c}input{width:min(100%,520px);border:1px solid #aebfbb;padding:9px 13px;border-radius:5px}
main{padding-top:8px}#count{font-size:14px;color:#41585c;margin-bottom:14px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(345px,100%),1fr));gap:18px}
article{display:flex;flex-direction:column;background:#fff;border:1px solid #dfe5e2;border-radius:7px;overflow:hidden}article[hidden]{display:none}
.art{display:flex;align-items:center;justify-content:center;aspect-ratio:1.55;background:white;border-bottom:1px solid #e8edea;padding:6px;overflow:hidden}
.art img{width:100%;height:100%;object-fit:contain}.interactive{color:#126861}.detail{padding:14px 18px 18px}small{color:#45716f}
h2{line-height:1.25;font-size:19px;margin:6px 0}h2 a{color:inherit;text-decoration:none}.detail p{font-size:14px;color:#495f63;margin:6px 0 12px}.data{font-size:13px}
</style><header><a href="../REPORT.md">Исследовательский отчёт</a><h1>Атлас кредитного риска</h1>
<p>Действующие карты в Тайване, сентябрь 2005 года. Графики открываются в полном размере. К каждому приложены исходные значения.</p>
<nav aria-label="Разделы">BUTTONS</nav><input id="query" type="search" aria-label="Поиск графиков" placeholder="Поиск по названию, признаку или метрике"></header>
<main><div id="count" aria-live="polite"></div><div class="grid">CARDS</div></main><script>
const buttons=[...document.querySelectorAll('button')],cards=[...document.querySelectorAll('article')],q=document.querySelector('#query');
let group='';function show(){let n=0;for(const c of cards){c.hidden=!!((group&&group!==c.dataset.group)||!c.textContent.toLowerCase().includes(q.value.toLowerCase().trim()));if(!c.hidden)n++}document.querySelector('#count').textContent='Графики: '+n+' из '+cards.length}
buttons.forEach(b=>b.onclick=()=>{group=b.dataset.filter;buttons.forEach(i=>i.setAttribute('aria-pressed',String(i===b)));show()});q.oninput=show;show();
</script></html>'''
    if (OUT/"REPORT.html").is_file():
        doc=doc.replace('href="../REPORT.md"', 'href="../REPORT.html"')
    if (ATLAS/"metrics_by_split.html").is_file():
        doc=doc.replace("Исследовательский отчёт</a>",'Исследовательский отчёт</a> · <a href="metrics_by_split.html">Метрики по выборкам</a>')
    (ATLAS/"index.html").write_text(doc.replace("BUTTONS","".join(buttons)).replace("CARDS","\n".join(cards)),encoding="utf-8")
    with (ATLAS/"all_figures.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print({k:sum(r["shelf"]==k for r in rows) for k in SHELVES.values()})


if __name__=="__main__":
    build()
