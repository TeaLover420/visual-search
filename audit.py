"""Вторая реализация показателей для проверки зафиксированного эксперимента."""
import math, json, statistics
import numpy as np
from prepare import *
def verify():
    folder=Path("results")
    rows=read(ROOT/"manifest.csv")
    qq=sorted([r for r in rows if r["role"]=="query" and r["split"]=="test"],key=lambda r:r["sku"])
    gg=sorted([r for r in rows if r["role"]=="gallery" and r["split"]=="test"],key=lambda r:r["sku"])
    code=[r["sku"] for r in qq]
    assert code==[r["sku"] for r in gg]==[r["sku"] for r in read(folder/"ranks.csv")]
    matrix=np.load(folder/"scores.npy")
    assert np.isfinite(matrix).all() and matrix.shape==(317,317)
    simple=np.load(folder/"baseline.npy")
    ground=json.loads((folder/"metrics.json").read_text())
    labels=defaultdict(dict)
    for r in read(ROOT/"labels_test_ai.csv"):
        labels[r["query_sku"]][r["candidate_sku"]]=int(r["grade"])
    assert len(labels)==30 and all(len(v)==20 and s not in v for s,v in labels.items())
    score={}
    def dcg(y):return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(y[:10]))
    full={(r["query_sku"],r["candidate_sku"]):int(r["grade"]) for r in read(ROOT/"top_ai.csv")}
    for s,t in full:
        if t in labels[s]: assert full[s,t]==labels[s][t]
    families={
        "sku":[r["family"] for r in qq],
        "ndcg":[r["family"] for r in qq if r["sku"] in labels and any(labels[r["sku"]].values())],
        "p5":[r["family"] for r in qq if r["sku"] in labels]
    }
    for name,m in [("baseline",simple),("cnn",matrix)]:
        exact=[]; graded=[]; first=[]; top=[]; strict=[]; precision=[]; same=0
        for i,s in enumerate(code):
            ranking=sorted(range(len(code)),key=lambda j:-m[i,j])
            first.append(int(i==ranking[0]))
            exact.append(int(i in ranking[:5]))
            others=[j for j in ranking if j!=i][:5]
            same+=sum(qq[i]["category"]==gg[j]["category"] for j in others)
            if s not in labels: continue
            assert len(others)==len(set(others))==5
            top.append(sum(full[s,code[j]]==2 for j in others)/5)
            y=[labels[s][code[j]] for j in ranking if code[j] in labels[s]]
            ideal=dcg(sorted(y,reverse=True))
            if ideal:graded.append(dcg(y)/ideal)
            if 2 in y:
                strict.append(y[:5].count(2)/y.count(2))
                precision.append(y[:5].count(2)/5)
        info=ground[name]
        assert abs(statistics.mean(first)-info["all"]["hit1"])<1e-10
        assert abs(statistics.mean(precision)-info["analogs"]["precision5"])<1e-10
        assert abs(statistics.mean(exact)/5-info["all"]["precision5"])<1e-10
        assert sum(exact)==info["all"]["hits"] and same==info["same_category_positions"]
        assert abs(statistics.mean(graded)-info["analogs"]["ndcg10"])<1e-10
        assert abs(statistics.mean(strict)-info["analogs"]["recall5"])<1e-10
        assert abs(statistics.mean(top)-json.loads((folder/"direct.json").read_text())[name]["precision5"])<1e-10
        score[name]={"sku":exact,"ndcg":graded,"p5":top}
    rng=np.random.default_rng(SEED)
    summary={}
    for metric in score["cnn"]:
        delta=np.array(score["cnn"][metric])-np.array(score["baseline"][metric])
        # Учитываем зависимость запросов внутри одной группы. Перевыбираем группы целиком.
        _,mapping=np.unique(families[metric],return_inverse=True)
        total=np.bincount(mapping,weights=delta)
        n=np.bincount(mapping)
        by_group=rng.integers(len(n),size=(10000,len(n)))
        b=total[by_group].sum(1)/n[by_group].sum(1)
        summary[metric]=dict(n=len(delta),groups=len(n),gain=float(delta.mean()),ci95=np.quantile(b,[.025,.975]).tolist())
    print(summary)
    return summary
if __name__=="__main__":
    (Path("results")/"bootstrap.json").write_text(json.dumps(verify(),indent=2))

