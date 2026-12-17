"""Резервная демонстрация и независимая оценка без сети. Содержит только тестовые фото."""
from prepare import *
import base64

def embedded(path):
    return "data:image/jpeg;base64,"+base64.b64encode((ROOT/path).read_bytes()).decode()

def build():
    photos=defaultdict(dict)
    for r in read(ROOT/"manifest.csv"):
        if r["split"]=="test" and r["role"]!="extra":
            info=photos[r["sku"]]
            info['category']={"CHAIR":"Кресло / стул","LAMP":"Лампа","TABLE":"Стол"}[r["category"]]
            info[r["role"]]=embedded(r["path"])
    for r in read("results/ranks.csv"):
        photos[r["sku"]].update(rank=int(r["rank"]),items=[[r[f"sku{k}"],float(r[f"score{k}"])] for k in range(1,6)],others=[])
    for r in read("results/alternatives_cnn.csv"):
        photos[r["query_sku"]]["others"].append([r["candidate_sku"],float(r["score"])])
    pool=read(ROOT/"top_pool.csv")
    assert len(photos)==317 and all(len(r["others"])==5 for r in photos.values())
    s=Path("offline_template.html").read_text("utf8")
    Path("Search_offline.html").write_text(s.replace("/*DATA*/",json.dumps([photos,pool],ensure_ascii=False)),"utf8")
if __name__=="__main__":build()
