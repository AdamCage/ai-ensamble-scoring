"""Publish the illustrated local research report; all figures retain their original files and data."""
from html import escape

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

from .prepare import OUT


def build():
    source=(OUT/"REPORT.md").read_text(encoding="utf-8")
    if any(f"<!-- {label} -->" in source for label in ("FINDINGS","TESTS","OPERATIONS","SHAP","REPLAY")):
        raise ValueError("Final report is still incomplete")
    html=MarkdownIt("commonmark",{"html":False}).enable("table").render(source)
    soup=BeautifulSoup(html,"html.parser")
    links=[]
    for i,heading in enumerate(soup.select("h2"),1):
        heading["id"]=f"s{i}"
        links.append(f'<a href="#s{i}">{escape(heading.get_text())}</a>')
    for img in soup.select("img"):
        src=img["src"]
        if not (OUT/src).is_file():
            raise FileNotFoundError(src)
        img["loading"]="lazy"
        link=soup.new_tag("a",href=src)
        img.wrap(link)
    doc='''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Кредитный риск · Результаты UCI 350</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f5;color:#182b30;font:17px/1.6 "Segoe UI",Arial,sans-serif}
.shell{max-width:1450px;margin:auto;display:grid;grid-template-columns:235px minmax(0,1000px);gap:52px;padding:45px 4vw}
nav{align-self:start;position:sticky;top:25px}nav a{display:block;color:#375458;font-size:14px;line-height:1.35;margin:0 0 15px}
nav>a:first-child{color:#006e69;font-weight:650;margin-bottom:26px}main{min-width:0;background:#fff;border:1px solid #dfe5e1;border-radius:7px;padding:clamp(22px,4vw,65px)}
h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.15;letter-spacing:-.03em}h1{font-size:clamp(34px,4vw,54px);margin:0 0 22px}
h2{font-size:31px;border-top:1px solid #cbd9d5;padding-top:28px;margin-top:45px}h3{font-size:20px;margin-top:30px}
a{color:#076b68;text-underline-offset:3px}p{margin:14px 0}table{border-collapse:collapse;font-size:14px;width:100%;margin:22px 0}
th,td{text-align:left;vertical-align:top;padding:9px 10px;border-bottom:1px solid #dce5e1}th{background:#e8f0ed}img{display:block;width:100%;max-height:680px;object-fit:contain;margin:23px 0}
pre{background:#f1f5f3;overflow:auto;padding:16px;font-size:13px}code{overflow-wrap:anywhere}
@media(max-width:850px){.shell{display:block;padding:18px}nav{position:static}nav a:not(:first-child){display:none}table{font-size:12px}th,td{padding:5px}}
</style><div class="shell"><nav><a href="atlas/index.html">Полный атлас графиков ↗</a>TOC</nav><main>CONTENT</main></div></html>'''
    (OUT/"REPORT.html").write_text(doc.replace("TOC","".join(links)).replace("CONTENT",str(soup)),encoding="utf-8")


if __name__=="__main__":
    build()
