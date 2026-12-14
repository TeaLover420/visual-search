"""Пересчитать сводную таблицу запуска. При новом составе выдачи оставляем прямую оценку пустой."""
import sys
from review import *
folder=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
stats=json.loads((folder/"metrics.json").read_text())
choice=json.loads((folder/"selection.json").read_text())
exps={e["name"]:e for e in read(folder/"experiments.csv")}
out=[]
def row(part,method,m,analog=None,flip=False,exp=None):
    e=exp or {}
    a=analog or {}
    def num(x):return "" if x is None else f"{float(x):.6f}".replace(".",",")
    def count(k):return a["queries"]-a[k+"_excluded"] if a else ""
    out.append([part,method,'да' if flip else 'нет',e.get("epoch",""),num(e.get("total_seconds")),m["hits"],m["n"],
        *[num(m[k]) for k in ("hit1","precision5","recall5","ndcg10")],
        num(a.get("ndcg10")),count("ndcg10"),num(a.get("precision5")),num(a.get("recall5")),count("precision5")])
row("validation","HSV + HOG",choice["baseline"],choice["baseline_analogs"])
n=choice["baseline_analogs"]
for t in read(folder/"validation.csv"):
    row("validation",t["name"],t,dict(ndcg10=t["analog_ndcg10"],precision5=t["analog_precision5"],recall5=t["analog_recall5"],queries=n["queries"],ndcg10_excluded=n["ndcg10_excluded"],
        precision5_excluded=n["precision5_excluded"]),t["flip"]=="True",exps.get(t["name"]))
for name in ("baseline","cnn"):
    row("test",choice["name"] if name=="cnn" else "HSV + HOG",stats[name]["all"],stats[name]["analogs"],name=="cnn" and choice["flip"])
for k,t in stats["stress"].items():row("test "+k,choice["name"],t,flip=choice["flip"])
with (folder/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f,delimiter=";")
    w.writerow(["Часть","Метод","Отражение","Эпоха","Время 12 эпох, с","Попадания SKU","Запросы SKU","Hit@1 SKU","Precision@5 SKU","Recall@5 SKU","NDCG@10 SKU","NDCG@10 аналоги","Запросы NDCG","Precision@5 аналоги","Recall@5 аналоги","Пулы с оценкой 2"])
    w.writerows(out)
try:
    direct=assess(folder,ROOT/"top_ai.csv")
except ValueError as exc:
    print(exc)
else:
    (folder/"direct.json").write_text(json.dumps(direct,indent=2))

