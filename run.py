"""CLI. Выполнять из корня проекта."""
import argparse
from fetch_data import fetch_missing
from demo import Catalog, Path, train_all, select, evaluate, curves, gallery_examples

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["data","train","evaluate","all"])
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    folder = args.folder or Path("results" if args.mode=="evaluate" else "current")
    fetch_missing()
    catalog = Catalog()
    if args.mode=="data":print("Все снимки и состав выборок проверены.")
    if args.mode in ("train","all"):
        if folder.resolve()==Path("results").resolve():
            parser.error("Контрольный результат защищён. Задайте другое имя папки.")
        train_all(catalog,folder)
        print(select(catalog,folder))
    if args.mode in ("evaluate","all"):
        export = Path("demo_run") if args.mode=="evaluate" else folder
        matrix,stats = evaluate(catalog,folder,export)
        curves(folder).savefig(export/"curves.png",dpi=150)
        gallery_examples(catalog,matrix,export)
        from review import assess
        try:
            print("Прямая оценка пяти других товаров",assess(export,Path("data/top_ai.csv")))
        except ValueError as exc:
            print("Пропуск дополнительной оценки",exc)
        print(stats)
