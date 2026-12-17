"""Внешняя оценка первых пяти результатов. Баллы и названия методов скрыты от оценщика."""
from prepare import *
import math, statistics

def make_pool(folder):
    pairs=read(ROOT/"pairs_test.csv")
    qq={r["query_sku"]:r["query_path"] for r in pairs}
    gg={r["sku"]:r["path"] for r in read(ROOT/"manifest.csv") if r["split"]=="test" and r["role"]=="gallery"}
    by=defaultdict(set)
    for name in ("baseline","cnn"):
        for r in read(folder/f"alternatives_{name}.csv"):
            by[r["query_sku"]].add(r["candidate_sku"])
    records=[]
    rng=random.Random(SEED)
    for sku,q in qq.items():
        candidates=sorted(by[sku])
        if not 5<=len(candidates)<=10 or sku in candidates: raise ValueError("Ошибка истории выдачи")
        rng.shuffle(candidates)
        for t in candidates:
            records.append(dict(query_sku=sku,query_path=q,candidate_sku=t,candidate_path=gg[t]))
    return records

def assess(folder,labels):
    pool=read(ROOT/"top_pool.csv")
    grades=read(labels)
    if len(pool)!=len(grades) or any(
        any(g.get(k)!=v for k,v in r.items()) or g.get("grade") not in {"0","1","2"}
        for r,g in zip(pool,grades)):
        raise ValueError("Проверьте строки оценок и соответствие снимков")
    scores={(r["query_sku"],r["candidate_sku"]):int(r["grade"]) for r in grades}
    if len(scores)!=len(pool): raise ValueError("Повтор оценки")
    # При близких баллах CPU и GPU могут по-разному расположить соседние карточки.
    # Можно засчитать уже виденную пару при любом её месте, но только для тех же фотографий.
    def key(r):
        return tuple(r[k] for k in ("query_sku","query_path","candidate_sku","candidate_path"))
    unseen={key(r) for r in make_pool(folder)}-{key(r) for r in pool}
    if unseen:
        raise ValueError(f"В выдаче есть новые пары без оценки ({len(unseen)}). Оцените их отдельно.")
    result={}
    queries={a for a,b in scores}
    for name in ("baseline","cnn"):
        by=defaultdict(list)
        unique=defaultdict(set)
        for r in read(folder/f"alternatives_{name}.csv"):
            s,t=r["query_sku"],r["candidate_sku"]
            if s in queries:
                if s==t or t in unique[s] or int(r["rank"])!=len(by[s])+1:
                    raise ValueError("Повтор карточки или нарушение порядка")
                unique[s].add(t)
                by[s].append(scores[s,t])
        if len(by)!=30 or any(len(v)!=5 for v in by.values()):raise ValueError("Неполная выдача")
        result[name]=dict(queries=len(by),positions=sum(map(len,by.values())),
            close=sum(v.count(2) for v in by.values()),partial=sum(v.count(1) for v in by.values()),
            with_close=sum(2 in v for v in by.values()),with_any=sum(any(v) for v in by.values()),
            precision5=statistics.mean(v.count(2)/5 for v in by.values()))
    return result

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--folder",type=Path,default=Path("results"))
    parser.add_argument("--labels",type=Path,default=ROOT/"top_ai.csv")
    args=parser.parse_args()
    print(json.dumps(assess(args.folder,args.labels),indent=2))
