"""После выбора по validation оцениваем ровно один набор весов и базовый метод."""
from engine import *
# %% Базовый метод и фиксация решения
def handcrafted(batch):
    """Гистограммы HSV дают цвет, HOG описывает направления границ в ячейках."""
    hog = cv2.HOGDescriptor((96,96),(32,32),(16,16),(16,16),9)
    vectors = []
    for im in batch.cpu().numpy():
        hsv = cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
        hist = np.concatenate([cv2.calcHist([hsv],[k],None,[16],[0,limit]).ravel()
                               for k,limit in enumerate((180,256,256))])
        shape = hog.compute(cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(96,96))).ravel()
        vectors.append(np.concatenate([v/max(1e-8,np.linalg.norm(v)) for v in (hist,shape)]))
    return F.normalize(torch.tensor(np.stack(vectors))).numpy()


def baseline(c, indices):
    q,g = np.split(handcrafted(c.x[indices.T.flatten()]),2)
    return q @ g.T


def pick(trials):
    """Сначала ограничиваем падение точного поиска, затем сравниваем аналоги."""
    trained=[t for t in trials if t["name"]!="frozen"]
    floor=max(t["recall5"] for t in trained)-CFG["max_recall_drop"]
    return max((t for t in trained if t["recall5"]>=floor),
               key=lambda t:(t["analog_ndcg10"],t["recall5"],t["ndcg10"]))


def select(c, folder):
    """В выборе участвуют только валидационные запросы и их оценки."""
    valid=c.splits["validation"]
    trials=[]
    for name in ["frozen", *CFG["variants"]]:
        network=pretrained() if name=="frozen" else restore(c,folder/f"{name}.pt")
        for flip in (False,True):
            mat=scores(network,c,valid,flip)
            m=metrics(ranks(mat))
            analog=analogs(mat,c,"validation")
            trials.append(dict(name=name,flip=flip,**m,analog_ndcg10=analog["ndcg10"],
                analog_precision5=analog["precision5"],analog_recall5=analog["recall5"]))
    best=pick(trials)
    write_csv(folder/"validation.csv",trials)
    simple=baseline(c,valid)
    save(folder/"selection.json",dict(**best,baseline=metrics(ranks(simple)),
         baseline_analogs=analogs(simple,c,"validation"),config=CFG,
         labels_sha256=hashlib.sha256((DATA/"labels_validation_ai.csv").read_bytes()).hexdigest(),
         sha256=hashlib.sha256((folder/(best["name"]+".pt")).read_bytes()).hexdigest()))
    return best


# %% Отдельная проверка аналогов
def graded(labels):
    """Для NDCG учитываем частичное сходство. Для P и R засчитываем только оценку 2."""
    y = np.array(labels)
    gain = (2.**y[:10]-1)/np.log2(np.arange(2,12))
    ideal = (2.**np.sort(y)[::-1][:10]-1)/np.log2(np.arange(2,12))
    n, h = int(sum(y==2)), int(sum(y[:5]==2))
    return [float(gain.sum()/ideal.sum()) if ideal.sum() else None,
            h/5 if n else None, h/n if n else None]


def analogs(matrix, c, part, path=None):
    """NDCG по всем ненулевым пулам. Для Precision и Recall нужна хотя бы одна двойка."""
    indices=c.splits[part]
    if matrix.shape!=(len(indices),len(indices)) or not np.isfinite(matrix).all():
        raise ValueError("Неверная матрица сходства")
    pairs=read_csv(DATA/f"pairs_{part}.csv")
    labels=read_csv(path or DATA/f"labels_{part}_ai.csv")
    if len(labels)!=600 or len(pairs)!=600 or any(
        any(r.get(k)!=v for k,v in pair.items()) for r,pair in zip(labels,pairs)):
        raise ValueError("Нужны все 600 пар в исходном порядке")
    by_sku = {c.rows[i]["sku"]:k for k,(i,j) in enumerate(indices)}
    pools = defaultdict(dict)
    for r in labels:
        if r["split"]!=part: raise ValueError("Перепутаны части разметки")
        a,b = by_sku[r["query_sku"]],by_sku[r["candidate_sku"]]
        if (a==b or b in pools[a] or r["grade"] not in ("0","1","2") or
            r["query_path"] != c.rows[indices[a,0]]["path"] or
            r["candidate_path"] != c.rows[indices[b,1]]["path"]):
            raise ValueError(f"Ошибка в оценках аналогов {r}")
        pools[a][b] = int(r["grade"])
    values = []
    for a,items in pools.items():
        if len(items)!=20:
            raise ValueError("Для каждого запроса нужны 20 разных кандидатов")
        values.append(graded([items[b] for b in sorted(items,key=lambda b:(-matrix[a,b],b))]))
    if len(values)!=30: raise ValueError("Нужно 30 запросов")
    result = {"queries":len(values)}
    for key,column in zip(("ndcg10","precision5","recall5"),zip(*values)):
        valid = [v for v in column if v is not None]
        result[key] = float(np.mean(valid)) if valid else None
        result[key+"_excluded"] = len(values)-len(valid)
    return result


# %% Устойчивость и выдача
def distort(x, mode):
    """Искажаем только запрос. Эталоны и порядок товаров остаются прежними."""
    if mode=="dark":
        return (0.45*x).byte()
    if mode=="blur":
        return F.avg_pool2d(x.permute(0,3,1,2).float(),7,1,3,count_include_pad=False).permute(0,2,3,1).byte()
    if mode!="jpeg":
        raise ValueError(mode)
    def jpeg(a):
        ok, data = cv2.imencode(".jpg", a[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY,20])
        if not ok:
            raise ValueError("Ошибка JPEG")
        return cv2.imdecode(data,1)[:,:,::-1]
    return torch.tensor(np.stack([jpeg(a) for a in x.cpu().numpy()]),device=x.device)


def top_five(row, index, hide=False):
    """По одному фото в каталоге на SKU. В режиме замены убираем известный SKU."""
    if row.ndim!=1 or not 0<=index<len(row) or not np.isfinite(row).all():
        raise ValueError("Некорректный запрос или балл сходства")
    top = np.argsort(-row, kind="stable")
    if hide:
        top = top[top!=index]
    return top[:5]


def evaluate(c, folder, export):
    export.mkdir(exist_ok=True,parents=True)
    chosen = json.loads((folder/"selection.json").read_text())
    path = folder/(chosen["name"]+".pt")
    if hashlib.sha256((DATA/"labels_validation_ai.csv").read_bytes()).hexdigest()!=chosen["labels_sha256"]:
        raise ValueError("Изменилась разметка валидации")
    if chosen["config"]!=CFG or hashlib.sha256(path.read_bytes()).hexdigest()!=chosen["sha256"]:
        raise ValueError("Изменились параметры или веса после выбора модели")
    net = restore(c,path)
    test = c.splits["test"]
    cats = np.array([c.rows[q]["category"] for q,g in test])
    skus = [c.rows[q]["sku"] for q,g in test]
    flip = chosen["flip"]
    q = encode(net,c.x[test[:,0]],flip)
    g = encode(net,c.x[test[:,1]],flip)
    matrix = (q @ g.T).cpu().numpy()
    summary = {"parameters":sum(p.numel() for p in net.parameters()),"model":chosen["name"]}
    for name,m in [("baseline",baseline(c,test)),("cnn",matrix)]:
        if name=="baseline":np.save(export/"baseline.npy",m)
        r = ranks(m)
        # Убираем известный исходный артикул до отбора первых пяти результатов.
        alternatives=np.stack([top_five(row,i,True) for i,row in enumerate(m)])
        match=cats[alternatives]==cats[:,None]
        write_csv(export/f"alternatives_{name}.csv",
            [dict(query_sku=skus[i],rank=k,candidate_sku=skus[j],score=float(m[i,j]),
                  query_category=cats[i],candidate_category=cats[j])
             for i,items in enumerate(alternatives) for k,j in enumerate(items,1)])
        summary[name] = dict(all=metrics(r), categories={k:metrics(r[cats==k]) for k in NAMES},
            other_category=float((cats[order(m)[:,:5]]!=cats[:,None]).mean()),
            analogs=analogs(m,c,"test"),
            same_category_positions=int(match.sum()),total_positions=int(match.size),
            all_five_same_category=int(match.all(axis=1).sum()),
            by_query_category={k:float(match[cats==k].mean()) for k in NAMES})
    summary["stress"] = {}
    for mode in ("dark","blur","jpeg"):
        v = encode(net,distort(c.x[test[:,0]],mode),flip)
        summary["stress"][mode] = metrics(ranks((v@g.T).cpu().numpy()))
    rows = []
    for i,rank in enumerate(ranks(matrix)):
        row = dict(sku=skus[i],category=cats[i],rank=int(rank))
        for k,j in enumerate(top_five(matrix[i],i),1):
            row[f"sku{k}"],row[f"score{k}"] = skus[j],float(matrix[i,j])
        rows.append(row)
    write_csv(export/"ranks.csv",rows)
    save(export/"metrics.json",summary)
    np.save(export/"scores.npy",matrix)
    return matrix,summary
