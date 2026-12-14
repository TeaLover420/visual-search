"""Проверка вариантов моделей по метаданным и снимкам, до разбиения и обучения."""
import csv, json, gzip, hashlib, re, unicodedata, argparse
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import numpy as np
from prepare import ROOT,read,write,title_key

def extract(source):
    """Из исходных метаданных ABO сохраняем лишь поля, нужные для аудита."""
    files=json.loads((ROOT/"sources.json").read_text())["objects"]
    wanted={r["sku"] for r in read(ROOT/"source_manifest.csv")}
    output=[]
    for file,digest in files.items():
        if not file.startswith("listings/"): continue
        p=source/file
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Другая ревизия метаданных {file}")
        with gzip.open(p,"rb") as lines:
            for line in lines:
                rec=json.loads(line)
                if rec["item_id"] not in wanted: continue
                def get(k):
                    values=rec.get(k,[])
                    return values[0]["value"] if values else ""
                dims=rec.get("item_dimensions",{})
                sizes=[round(float(v["normalized_value"]["value"]),1) for v in dims.values() if
                       v.get("normalized_value",{}).get("unit")=="inches"]
                output.append(dict(sku=rec["item_id"],brand=get("brand"),number=get("model_number"),
                                   model=get("model_name"),
                                   inches=" ".join(map(str,sorted(sizes))) if len(sizes)==3 and min(sizes)>0 else ""))
    if len(output)!=len(wanted) or {r["sku"] for r in output}!=wanted:raise ValueError("Неполные метаданные")
    write(ROOT/"catalogue.csv",sorted(output,key=lambda r:r["sku"]))

def norm(s):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",s).casefold()))

def metadata_edges(rows):
    """Серия в переводах обычно сохраняет имя при смене языка, размеров и артикула."""
    names=set(norm((ROOT/"series_terms.txt").read_text("utf-8-sig")).split())
    meta={r["sku"]:r for r in read(ROOT/"catalogue.csv")}
    by=defaultdict(list)
    for r in rows:
        if r["role"]!="gallery":continue
        s=r["sku"]
        x=meta[s]
        brand=norm(x["brand"]).replace("amazon basics","amazonbasics").split(" by amazon")[0]
        category=brand+"|"+r["category"]+"|"
        by["source_family",r["family"]].append(s)
        by["title_or_prefix",title_key(r["title"])].append(s)
        for t in (set(norm(r["title"]).split())&names):
            by["series",brand+"|"+t].append(s)
        if x["inches"]:by["dimensions",category+x["inches"]].append(s)
        if x["number"]:
            by["number",norm(x["number"])].append(s)
            base=re.match(r"^(.*?\d{3,})",x["number"].casefold())
            if base and len(base[1])>=4:by["model_root",brand+"|"+base[1]].append(s)
        if x["model"]:by["model",brand+"|"+norm(x["model"])].append(s)
    for (reason,key),codes in sorted(by.items()):
        for a,b in combinations(sorted(codes),2):
            yield a,b,reason

def feature_edges(rows):
    """Готовые признаки ImageNet помогают найти пары кадров с изменившимся фоном."""
    from engine import pixels,pretrained,encode,DEVICE,torch,ThreadPoolExecutor
    net=pretrained()
    with ThreadPoolExecutor(8) as pool:
        images=torch.tensor(np.stack(list(pool.map(pixels,rows))),device=DEVICE)
    feat=encode(net,images).cpu().numpy()
    cols=[]
    for i in range(0,len(rows),256):
        m=feat[i:i+256]@feat.T
        for a,b in zip(*np.where(m>=0.97)):
            if i+a>=b: continue
            x,y=rows[i+a],rows[b]
            if x["sku"]==y["sku"]:continue
            cols.append(dict(left=x["sku"],right=y["sku"],image_left=x["image_id"],image_right=y["image_id"],cosine=f"{m[a,b]:.7f}"))
    write(ROOT/"similar_views.csv",cols)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--features",action="store_true")
    args=parser.parse_args()
    if args.source:extract(args.source)
    if args.features:feature_edges(read(ROOT/"source_manifest.csv"))

