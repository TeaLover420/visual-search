from pathlib import Path
import nbformat as nb
book=nb.v4.new_notebook(metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"colab":{"name":"TEST05_ResNet18.ipynb"}})
def md(s): book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):
    compile(s.strip(),"<cell>","exec")
    book.cells.append(nb.v4.new_code_cell(s.strip()))
def include(name):
    for part in Path(name+'.py').read_text('utf8').split('# %% ')[1:]:
        title,body=part.split('\n',1)
        md("### "+title)
        code(body)
md("""# TEST 05. Поиск товаров с ResNet-18
**Вититнев Александр · Нейронные сети**

Покупателю нужна вторая такая же лампа или похожая замена. На вход подаётся один снимок из отложенной выборки. На выходе пять разных карточек, отсортированных по косинусу. Три категории — лампы, столы, кресла и стулья (последние объединены).

**Для защиты** выберите «Выполнить все», разрешите подключение своего Диска и перейдите к последней ячейке. По умолчанию блокнот загружает веса ResNet-18 после дообучения на ABO, заново кодирует фотографии и пересчитывает метрики. Достаточно CPU. Для полного эксперимента на GPU задайте в первой ячейке `DEMO_ONLY = False` и выполните всё заново. Каждый эксперимент начинает с [весов ResNet-18 для ImageNet с Hugging Face](https://huggingface.co/timm/resnet18.a1_in1k). Стандартную архитектуру берём из torchvision. Вызов weights=None отключает автоматическую загрузку альтернативных весов torchvision. Следующей строкой загружаются параметры Hugging Face.

Храните [оба архива в папке проекта](https://drive.google.com/drive/folders/1FIYLLqJ5hW3Hm-QMjgO3D4_EhUNIghsv) или рядом с блокнотом в корне «Моего диска». При локальном запуске распакуйте их в одну папку с блокнотом. Результаты контрольного запуска лежат в results, нового обучения — в current.""")
code("""DEMO_ONLY = True
from pathlib import Path
import os, sys, zipfile, shutil, subprocess
if 'google.colab' in sys.modules:
    from google.colab import drive
    drive.mount('/content/drive')
    root = Path('/content/drive/MyDrive')
    places = [Path('/content'), root/'ChatGPT'/'TEST 05 — Поиск товаров с ResNet-18', root]
    work = Path('/content/test05_resnet')
    work.mkdir(exist_ok=True)
    for name in ['TEST05_Code.zip','TEST05_ABO.zip']:
        source = next((p/name for p in places if (p/name).is_file()),None)
        if source is None:
            if name=='TEST05_Code.zip':
                raise FileNotFoundError('Положите TEST05_Code.zip в корень Моего диска и повторите запуск.')
            continue
        local = work/name
        shutil.copyfile(source,local)
        with zipfile.ZipFile(local) as z:
            z.extractall(work)
    os.chdir(work)
    import importlib.util
    if importlib.util.find_spec('safetensors') is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q','safetensors==0.6.2'])
    if not Path('data/images').exists():
        subprocess.check_call([sys.executable,'-m','pip','install','-q','datasets==4.4.1'])
print('Папка запуска', Path.cwd())""")

for part in Path('engine.py').read_text('utf8').split('# %% ')[1:]:
    title,body=part.split('\n',1)
    md("### "+title)
    if title.startswith("Готовая"):
        md("У ResNet есть короткие связи, по которым вход блока прибавляется к результату его свёрток. Удаляем классификатор на 1 000 классов ImageNet. Это позволяет сравнивать новые товары без списка заранее известных артикулов.")
    code(body)
    if title.startswith("Защита"):
        md("""## Данные и разбиение
[Amazon Berkeley Objects](https://huggingface.co/datasets/huggingface/amazon-berkeley-objects), CC BY 4.0, images_small. Архив содержит локальную копию выборки. Если её нет, функция ниже импортирует фотографии из Hugging Face. Контрольные суммы служат для проверки целостности.

Из метаданных исходного релиза выбраны товары с 2–4 снимками. Манифест фиксирует разделение примерно 70/15/15 по SKU с seed 42. Один товар и известные варианты модели остаются внутри одной части. На тесте 317 других товаров, по одному запросу и одной карточке на каждый. Дополнительные ракурсы используем только при обучении. По лампам обучающих кадров заметно меньше. В кадре иногда встречается несколько предметов.""")
        include("fetch_data")
        code("""fetch_missing()
catalog = Catalog()
print('Устройство', DEVICE, 'Версия PyTorch', torch.__version__)
for part,idx in catalog.splits.items():
    print(part, len(idx), 'товаров,', sum(r['split']==part for r in catalog.rows), 'фото')
print('Причины исключения отдельных снимков',Counter(r['reason'] for r in read_csv(DATA/'removed.csv')))""")
md("""## Что сравниваем
На валидации сначала измеряем качество исходной ResNet-18 (frozen). Затем запускаем три независимых эксперимента из одних весов ImageNet. В last обновляем последнюю из четырёх ступеней, в two две последние, в all всю сеть. Одинаковая контрастивная потеря учит сближать снимки одного артикула. Каждая фотография имеет один парный ракурс и 80 других снимков в пакете. При поиске вычисляем косинус по 512 признакам.

Базовый метод сравнивает цвета и контуры. Для каждой сети выбираем эпоху с лучшим Recall@5 на validation, при равенстве сравниваем NDCG@10. На этих же данных проверяем усреднение исходного и отражённого изображения. Финальная проверка использует единственную выбранную сеть.""")
include('evaluation')
code("""folder = Path("results" if DEMO_ONLY else "current")
if DEMO_ONLY:
    print("Контрольный прогон. Используем веса ResNet-18 после дообучения на ABO.")
else:
    train_all(catalog,folder)
    select(catalog,folder)
for r in read_csv(folder/'validation.csv'):
    print(r['name'], 'с отражением' if r['flip']=='True' else 'без отражения', round(100*float(r['recall5']),2),'%')
decision = json.loads((folder/'selection.json').read_text())
print('Выбран вариант',decision['name'],'отражение',decision['flip'])""")
md("""## Тест на других товарах
Цель автоматического поиска — Recall@5 выше 70%. Если нужная карточка одна, Precision@5 в пять раз меньше Recall@5. NDCG@10 учитывает позицию в десятке. Для аналогов цель — прирост NDCG@10 на 0,05 к базовому методу. В пилоте два ИИ независимо оценили по 12 наборов из 20 других артикулов по шкале от 0 до 2. Для Precision и Recall считаем только близкие аналоги с оценкой 2. Нет подтверждения от покупателей.""")
code("""export = Path("demo_run") if DEMO_ONLY else folder
matrix, report = evaluate(catalog,folder,export)
for key in ('baseline','cnn'):
    m = report[key]['all']
    print(f"{key} — найдено {m['hits']} из {m['n']}, Recall@5 {m['recall5']:.1%}, NDCG@10 {m['ndcg10']:.3f}")
    print(f"Hit@1 {m['hit1']:.1%}, Precision@5 {m['precision5']:.1%}")
    print('Аналоги, пилот', report[key]['pilot'])
for key,val in report['cnn']['categories'].items():
    print(NAMES[key],val['hits'],'из',val['n'])
for mode,m in report['stress'].items():
    print(mode, round(100*m['recall5'],1),'%')
print('Цель точного поиска достигнута',report['cnn']['all']['recall5']>CFG['recall_target'])
for k in 'ab':
    delta = report['cnn']['pilot'][k]['ndcg10']-report['baseline']['pilot'][k]['ndcg10']
    print('Изменение NDCG@10 в пилоте',k,round(delta,3),'цель достигнута',delta>=CFG['analog_gain_target'])""")
parts=Path("demo.py").read_text("utf8").split("# %% ")
code(parts[1].split('\n',1)[1])
md("""## Как заметить переобучение
Сравниваем равные по размеру каталоги. Если на знакомых товарах поиск продолжает улучшаться, а на валидации ухудшается, используем ранее сохранённую эпоху. В выбранном опыте максимум валидации достигнут на 12-й эпохе. Явного падения к концу нет. Темнота и размытие ухудшают результат. Сеть может выбрать крупное кресло вместо маленькой лампы в интерьере. Сходство не гарантирует совпадения размеров, материалов или совместимости.""")
code("""fig = curves(folder)
fig.savefig(export/'curves.png',dpi=150)
plt.show()
plt.close(fig)
gallery_examples(catalog,matrix,export)
from IPython.display import display, Image as Preview
for sku_code in EXAMPLES:
    display(Preview(filename=str(export/f'{sku_code}.png'),width=1050))""")
md("""## Поиск по тестовой фотографии
В списке «Фото» выбирается тип **запроса**. Сеть всегда сравнивает снимок со всеми 317 товарами. Попробуйте лампу B073P39KQP и включите «Скрыть тот же артикул», чтобы увидеть другие модели. Проверьте ошибку B073P3NK7T и более удачный пример B07B4SCBPS в интерьере. Баллы над карточками — косинусное сходство, их нельзя читать как вероятность совпадения.""")
code(parts[2].split('\n',1)[1]+"\ncontrols = interactive(catalog,folder)")
nb.validate(book)
nb.write(book,'TEST05_ResNet18.ipynb')

