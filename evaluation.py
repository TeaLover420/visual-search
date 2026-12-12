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


def select(c, folder):
    """До открытия test выбираем вариант и проверяем усреднение с отражением."""
    valid = c.splits["validation"]
    trials = []
    for name in ["frozen", *CFG["variants"]]:
        network = pretrained() if name=="frozen" else restore(c, folder/f"{name}.pt")
        for flip in (False,True):
            m = metrics(ranks(scores(network,c,valid,flip)))
            trials.append(dict(name=name, flip=flip, **m))
    best = max((t for t in trials if t["name"]!="frozen"),key=lambda t:(t["recall5"],t["ndcg10"]))
    write_csv(folder/"validation.csv",trials)
    save(folder/"selection.json",dict(**best,baseline=metrics(ranks(baseline(c,valid))),
        config=CFG,sha256=hashlib.sha256((folder/(best["name"]+".pt")).read_bytes()).hexdigest()))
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


def analogs(matrix, c, indices, rater):
    by_sku = {c.rows[i]["sku"]:k for k,(i,j) in enumerate(indices)}
    pools = defaultdict(dict)
    for r in read_csv(DATA/f"labels_test_ai_{rater}.csv"):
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
    top = np.argsort(-row, kind="stable")
    if hide:
        top = top[top!=index]
    return top[:5]


def evaluate(c, folder, export):
    export.mkdir(exist_ok=True,parents=True)
    chosen = json.loads((folder/"selection.json").read_text())
    path = folder/(chosen["name"]+".pt")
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
        r = ranks(m)
        summary[name] = dict(all=metrics(r), categories={k:metrics(r[cats==k]) for k in NAMES},
            other_category=float((cats[order(m)[:,:5]]!=cats[:,None]).mean()),
            pilot={k:analogs(m,c,test,k) for k in "ab"})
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
