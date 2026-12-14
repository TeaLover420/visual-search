"""Воспроизводимое разбиение зафиксированной подвыборки Amazon Berkeley Objects."""
import csv, hashlib, random, re, unicodedata, json
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
import numpy as np

ROOT = Path("data")
SPLITS = ("train", "validation", "test")
SEED = json.loads(Path("config.json").read_text(encoding="utf-8"))["seed"]

def key(s):
    return hashlib.sha256(f"{SEED}/{s}".encode()).digest()

def title_key(text):
    """Название целиком и длинное общее начало для цветов и модификаций."""
    tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    start = " ".join(tokens[:9])
    return start if len(start)>=45 else " ".join(tokens)

def read(path):
    with open(path,encoding="utf-8-sig",newline="") as src:
        return list(csv.DictReader(src))

def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def reproduce(rows):
    """Повторяем исходное деление примерно 70/15/15 по группам связанных SKU."""
    counts=Counter()
    groups=defaultdict(Counter)
    for r in rows:
        if r["role"]=="gallery":
            counts[r["category"]]+=1
            groups[r["family"]][r["category"]]+=1
    dest={}
    current=Counter()
    for group in sorted(groups,key=lambda g:(-sum(groups[g].values()),key(g))):
        def cost(s):
            ratio={"train":0.70,"validation":0.15,"test":0.15}[s]
            return sum(((current[k,s]+v-counts[k]*ratio)**2 -
                        (current[k,s]-counts[k]*ratio)**2)/counts[k]
                       for k,v in groups[group].items())
        s=min(SPLITS,key=cost)
        dest[group]=s
        for k,v in groups[group].items():
            current[k,s]+=v
    return [dict(r,split=dest[r["family"]]) for r in rows]

def thumbnail(r):
    path=ROOT/r["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
        raise ValueError(f"Испорчен исходный файл {path}")
    with Image.open(path) as im:
        rgb=im.convert("RGB")
        digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        a=np.array(ImageOps.pad(rgb,(32,32),color="white"),np.float32)
    a-=a.mean()
    return (rgb.size,digest),a.ravel()/max(np.linalg.norm(a),1e-8)

def rgb_edges(rows):
    """Проверяем все файлы и находим почти совпадающие пары маленьких фотографий."""
    with ThreadPoolExecutor(8) as pool:
        digests,thumbs=zip(*pool.map(thumbnail,rows))
    if len(set(digests))!=len(rows):
        raise ValueError("Повтор декодированных пикселей")
    a=np.stack(thumbs)
    result=[]
    for start in range(0,len(a),256):
        scores=a[start:start+256]@a.T
        for i,j in zip(*np.where(scores>=0.98)):
            if start+i>=j:continue
            x,y=rows[start+i],rows[j]
            if x["sku"]!=y["sku"]:
                result.append(dict(left=x["sku"],right=y["sku"],image_left=x["image_id"],
                                   image_right=y["image_id"],cosine=f"{scores[i,j]:.5f}"))
    return result

def grouped(rows, visual=None):
    """Связанные товары делят одну часть даже при цепочке из нескольких соответствий."""
    from variants import metadata_edges
    owner={r["image_id"]:r["sku"] for r in rows}
    parent={r["sku"]:r["sku"] for r in rows}
    def find(k):
        if parent[k]!=k:parent[k]=find(parent[k])
        return parent[k]
    edges=set(metadata_edges(rows))
    for label,items in [("rgb32",visual if visual is not None else read(ROOT/"similar_rgb.csv")),
                        ("imagenet",read(ROOT/"similar_views.csv"))]:
        for pair in items:
            a,b=pair["left"],pair["right"]
            if owner[pair["image_left"]]!=a or owner[pair["image_right"]]!=b or float(pair["cosine"])<(.97 if label=="imagenet" else .98):
                raise ValueError("Проверьте соответствие похожих снимков и артикулов")
            edges.add((min(a,b),max(a,b),label))
    for x,y,_ in sorted(edges):
        a,b=sorted((find(x),find(y)))
        parent[b]=a
    log=[dict(left=x,right=y,reason=reason) for x,y,reason in sorted(edges)]
    return [dict(r,family=find(r["sku"])) for r in rows],log

def pools(rows,part):
    """Фиксируем варианты до обучения, без доступа к баллам алгоритмов."""
    pool=[]
    queries=[r for r in rows if r["split"]==part and r["role"]=="query"]
    cards=[r for r in rows if r["split"]==part and r["role"]=="gallery"]
    for category in sorted({r["category"] for r in queries}):
        choices=sorted([r for r in queries if r["category"]==category],key=lambda r:key("query/"+r["sku"]))
        for q in choices[:10]:
            rng=random.Random(key("candidate/"+q["sku"]))
            near=[r for r in cards if r["category"]==category and r["sku"]!=q["sku"]]
            far=[r for r in cards if r["category"]!=category]
            group=rng.sample(near,16)+rng.sample(far,4)
            rng.shuffle(group)
            for item in group:
                pool.append(dict(split=part,query_sku=q["sku"],query_path=q["path"],
                                 candidate_sku=item["sku"],candidate_path=item["path"]))
    return pool

if __name__=="__main__":
    src=read(ROOT/"source_manifest.csv")
    if src!=reproduce(src):raise ValueError("Не удалось воспроизвести старое разбиение")
    rgb=rgb_edges(src)
    write(ROOT/"similar_rgb.csv",rgb)
    fresh,log=grouped(src,rgb)
    final=reproduce(fresh)
    write(ROOT/"manifest.csv",final)
    write(ROOT/"relations.csv",log)
    print("Товары",Counter((r["split"],r["category"]) for r in final if r["role"]=="gallery"))
    print("Снимки",Counter((r["split"],r["category"]) for r in final))
    print("Группы",Counter({k:len({r["family"] for r in final if r["split"]==k}) for k in SPLITS}))
    print("Причины связей",Counter(r["reason"] for r in log))
    for part in ("validation","test"):
        write(ROOT/f"pairs_{part}.csv",pools(final,part))
