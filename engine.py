"""Поиск по фотографиям. Код разделён на те же этапы, что и в Colab."""
# %% Параметры и окружение
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

CFG = json.loads(Path("config.json").read_text(encoding="utf-8"))
DATA = Path("data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")
AMP = DEVICE.type == "cuda"
DTYPE = torch.bfloat16 if AMP and torch.cuda.is_bf16_supported() else torch.float16
torch.set_num_threads(4)
cv2.setNumThreads(1)
NAMES = {"CHAIR": "Кресло / стул", "TABLE": "Стол", "LAMP": "Лампа"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# %% Защита от утечек и загрузка снимков
def audit(rows):
    """Проверяем принадлежность каждого товара и семейства только одной выборке."""
    owner, roles, hashes, paths = {}, defaultdict(list), set(), set()
    if not rows:
        raise ValueError("Пустой манифест")
    from prepare import title_key
    fields, image_ids = {}, set()
    parts_seen = set()
    for r in rows:
        group = (r["category"],r["family"])
        if fields.setdefault(r["sku"],group)!=group or r["image_id"] in image_ids:
            raise ValueError("Проверьте семейства, категории и уникальность кадров")
        image_ids.add(r["image_id"])
        key = r["split"]
        if key not in {"train", "validation", "test"} or r["category"] not in NAMES:
            raise ValueError(f"Ошибка разметки {r}")
        parts_seen.add(key)
        name = title_key(r["title"])
        if not name or owner.setdefault(("title",name),key)!=key:
            raise ValueError("Название или модификация в разных частях")
        if not r["image_id"] or not r["path"] or not r["sha256"]:
            raise ValueError("Не хватает данных о фотографии")
        for field in ("sku", "family"):
            value = r[field]
            if not value or owner.setdefault((field, value), key) != key:
                raise ValueError(f"Утечка или пропуск в поле {field} у {value}")
        if r["sha256"] in hashes or r["path"] in paths:
            raise ValueError("Повторное использование фотографии")
        hashes.add(r["sha256"])
        paths.add(r["path"])
        roles[r["sku"]].append(r["role"])
    if len(parts_seen)!=3: raise ValueError("Нужны три непустые части")
    for sku, group in roles.items():
        if sorted(group) != ["extra"] * (len(group)-2) + ["gallery", "query"] or len(group)>4:
            raise ValueError(f"Проверьте ракурсы {sku}")
    # После сборки групп ни одна найденная связь не должна пересекать границу частей.
    for link in read_csv(DATA/"relations.csv"):
        if owner[("sku",link["left"])] != owner[("sku",link["right"])]:
            raise ValueError(f"Вариант модели в разных частях по признаку {link['reason']}")
    return Counter((r["split"], r["category"]) for r in rows)


def pixels(row):
    """Проверяем целостность JPEG. Белые поля сохраняют пропорции предмета."""
    from io import BytesIO
    raw = (DATA / row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Повреждено фото " + row["path"])
    with Image.open(BytesIO(raw)) as im:
        return np.asarray(ImageOps.pad(im.convert("RGB"), (CFG["size"],)*2, color="white"))


class Catalog:
    """Снимки храним как uint8 на устройстве. Повторно читать JPEG на каждой эпохе не нужно."""
    def __init__(self):
        if hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest()!=CFG["manifest_sha256"]:
            raise ValueError("Изменился состав выборок. Проверьте манифест.")
        self.rows = read_csv(DATA/"manifest.csv")
        print(audit(self.rows))
        with ThreadPoolExecutor(8) as pool:
            array = np.stack(list(pool.map(pixels, self.rows)))
        self.x = torch.from_numpy(array).to(DEVICE)
        self.splits = {}
        for part in ("train", "validation", "test"):
            by_sku = defaultdict(dict)
            for i, row in enumerate(self.rows):
                if row["split"] == part:
                    by_sku[row["sku"]][row["role"]+str(i) if row["role"]=="extra" else row["role"]] = i
            products = [by_sku[k] for k in sorted(by_sku)]
            # Один и тот же порядок артикулов в запросах и каталоге даёт правильную диагональ.
            self.splits[part] = np.array([[p["query"], p["gallery"]] for p in products])
            if part == "train":
                self.views = [list(p.values()) for p in products]

# %% Готовая ResNet-18 с Hugging Face
from torchvision.models import resnet18
from safetensors.torch import load_file


def pretrained():
    """Берём фиксированную ревизию весов ImageNet. Загрузка требуется только для обучения."""
    path = Path("model.safetensors")
    if not path.exists():
        import requests
        url = f"https://huggingface.co/{CFG['source']}/resolve/{CFG['revision']}/model.safetensors"
        response = requests.get(url,timeout=180)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=CFG["sha256"]:
            raise ValueError("Неверная версия весов Hugging Face")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=CFG["sha256"]:
        raise ValueError("Файл model.safetensors повреждён")
    # torchvision создаёт стандартную архитектуру. Сразу загружаем ВСЕ параметры HF.
    net = resnet18(weights=None)
    net.load_state_dict(load_file(str(path)), strict=True)
    # Вместо вероятностей классов ImageNet берём 512 признаков после усреднения.
    net.fc = nn.Identity()
    return net.to(DEVICE,memory_format=torch.channels_last).eval()


def unfreeze(net,depth):
    """Фиксируем остальные веса и статистики BatchNorm даже во время обучения."""
    net.requires_grad_(False)
    parts = {1:[net.layer4],2:[net.layer3,net.layer4],4:[net]}[depth]
    for part in parts:
        part.requires_grad_(True)
    return parts


def restore(catalog, path):
    """Демо восстанавливает все веса уже дообученной сети из папки проекта."""
    net = resnet18(weights=None)
    net.fc = nn.Identity()
    net.load_state_dict(torch.load(path, map_location="cpu",weights_only=True))
    return net.to(DEVICE,memory_format=torch.channels_last).eval()


# %% Нормализация и контрастивное обучение
def transform(x, training=False):
    """Только для train меняем масштаб, сдвиг, отражение и освещение."""
    x = x.permute(0,3,1,2).float()/255
    if training:
        rand = torch.rand(len(x), 6, device=x.device)
        scale = 0.88 + 0.24*rand[:,0]
        theta = torch.zeros(len(x),2,3,device=x.device)
        theta[:,0,0] = scale*torch.where(rand[:,1]<0.5,-1.,1.)
        theta[:,1,1] = scale
        theta[:,:,2] = (rand[:,2:4]-0.5)*0.20
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        x = x * (0.78+0.38*rand[:,4,None,None,None]) + 0.08*(rand[:,5,None,None,None]-0.5)
    mean = x.new_tensor([0.485,0.456,0.406])[None,:,None,None]
    std = x.new_tensor([0.229,0.224,0.225])[None,:,None,None]
    return ((x.clamp(0,1)-mean)/std).contiguous(memory_format=torch.channels_last)


def objective(z):
    """Каждой фотографии нужно найти парный ракурс среди всех остальных фото пакета."""
    idx = torch.arange(len(z),device=z.device)
    similarities = (z @ z.T) / CFG["temperature"]
    similarities.fill_diagonal_(-1e4)
    # Соседи в пакете составляют пары 0 и 1, 2 и 3 и так далее.
    return F.cross_entropy(similarities,idx ^ 1)


# %% Оценка точного артикула
@torch.inference_mode()
def encode(net, images, flip=False):
    net.eval()
    out = []
    for batch in images.split(64):
        x = transform(batch)
        z = F.normalize(net(x))
        if flip:
            z = F.normalize(z + F.normalize(net(x.flip(3))))
        out.append(z)
    return torch.cat(out)


def scores(net, catalog, indices, flip=False):
    """Ни артикул, ни категория запроса в расчёт сходства не поступают."""
    vec = encode(net, catalog.x[indices.T.flatten()], flip)
    q, g = vec.chunk(2)
    return (q @ g.T).cpu().numpy()


def order(matrix):
    return np.argsort(-matrix, axis=1, kind="stable")


def ranks(matrix):
    if matrix.ndim!=2 or len(matrix)==0 or matrix.shape[1]!=len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Ожидается квадратная матрица конечных баллов")
    return (order(matrix)==np.arange(len(matrix))[:,None]).argmax(1)+1


def metrics(rank):
    at5 = rank<=5
    return dict(n=len(rank), hits=int(at5.sum()), hit1=float((rank==1).mean()),
                recall5=float(at5.mean()), precision5=float(at5.mean()/5),
                ndcg10=float(np.mean((rank<=10)/np.log2(1+rank))))


# %% Обучение и выбор по validation
def train_one(catalog, name, depth, output):
    seed = CFG["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    ids = list(range(len(catalog.views)))
    if CFG["batch_sku"]<2 or len(ids)%CFG["batch_sku"]==1:
        raise ValueError("Измените batch_sku, чтобы в пакете было минимум два товара")
    net = pretrained()
    parts = unfreeze(net,depth)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=0.02, fused=AMP)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, CFG["lr"], epochs=CFG["epochs"],
                    steps_per_epoch=(len(ids)+CFG["batch_sku"]-1)//CFG["batch_sku"], pct_start=0.12)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and DTYPE==torch.float16)
    best, history = (-1,-1), []
    started = time.perf_counter()
    probe = catalog.splits["train"][np.random.default_rng(seed).choice(len(ids),len(catalog.splits["validation"]),replace=False)]
    for epoch in range(1, CFG["epochs"]+1):
        net.eval()
        for part in parts:
            part.train()
        rng.shuffle(ids)
        total = torch.zeros((),device=DEVICE)
        for start in range(0,len(ids),CFG["batch_sku"]):
            batch = ids[start:start+CFG["batch_sku"]]
            photos = [k for sku in batch for k in rng.sample(catalog.views[sku],2)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, dtype=DTYPE, enabled=AMP):
                raw = net(transform(catalog.x[photos],True))
            loss = objective(F.normalize(raw.float()))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            schedule.step()
            total += loss.detach()*len(batch)
        val = metrics(ranks(scores(net,catalog,catalog.splits["validation"])))
        train = metrics(ranks(scores(net,catalog,probe)))
        row = dict(name=name,epoch=epoch,loss=float(total)/len(ids),train5=train["recall5"],
                   val5=val["recall5"],val_ndcg=val["ndcg10"],seconds=time.perf_counter()-started)
        history.append(row)
        key = (row["val5"],row["val_ndcg"])
        if key > best:
            best, chosen = key, row
            torch.save(net.state_dict(), output/f"{name}.pt")
        if epoch%5==0 or epoch==1:
            print(name,epoch,round(row["loss"],3),round(row["val5"],3),round(row["seconds"],1),flush=True)
    write_csv(output/f"{name}.csv",history)
    return dict(chosen, trainable=sum(p.numel() for p in net.parameters() if p.requires_grad), total_seconds=history[-1]["seconds"])


def train_all(catalog, output):
    output.mkdir(exist_ok=True,parents=True)
    rows = [train_one(catalog,k,w,output) for k,w in CFG["variants"].items()]
    write_csv(output/"experiments.csv", rows)
    return rows


