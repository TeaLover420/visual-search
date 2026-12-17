"""Восстановление JPEG с Hugging Face для запуска без архива снимков."""
from engine import *
# %% Импорт Amazon Berkeley Objects
def fetch_missing(source=False):
    """Читаем нужные строки набора images_small за один импорт без отдельных HTTP-запросов."""
    rows = read_csv(DATA/("source_manifest.csv" if source else "manifest.csv"))
    if not source: audit(rows)
    pending = {"images/small/" + r["path"].split("/",1)[1]:r for r in rows
               if not (DATA/r["path"]).is_file()}
    if not pending:
        print("Все фотографии есть локально.")
        return
    from datasets import load_dataset, Image as DatasetImage
    hf = load_dataset("huggingface/amazon-berkeley-objects","images_small",
            revision="b3eef2456b77d99ff7d6a9a3be758168f2e4ffa8",split="train",
            filters=[("path","in",list(pending))],verification_mode="no_checks",num_proc=4)
    for image in hf.cast_column("image",DatasetImage(decode=False)):
        meta = pending.pop(image["path"],None)
        if meta is None:
            continue
        dest = DATA/meta["path"]
        content = image["image"]["bytes"]
        if hashlib.sha256(content).hexdigest()!=meta["sha256"]:
            raise ValueError(f"Другая версия снимка {dest}")
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(content)
    if pending:
        raise RuntimeError(f"Не удалось получить {len(pending)} фотографий")
