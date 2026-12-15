"""Пересобрать читаемый блокнот из тех же функций, которые использует CLI."""
from pathlib import Path
import nbformat as nb
from hashlib import sha256
name='Visual_Search_08.ipynb'
book=nb.v4.new_notebook(metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"colab":{"name":name}})
def md(s): book.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s):
    compile(s.strip(),"<cell>","exec")
    book.cells.append(nb.v4.new_code_cell(s.strip()))
def parts(filename):
    for text in Path(filename+'.py').read_text('utf8').split('# %% ')[1:]:
        yield text.split('\n',1)
md("""# Поиск визуально похожих товаров
Александр Вититнев. Нейронные сети. Версия 08.

**Выберите фото товара. Получите пять других артикулов по визуальному сходству.** В демонстрации доступны 317 отложенных запросов. Чтобы проверить узнавание того же товара с другого ракурса, снимите флажок в конце блокнота.

**Для показа** оставьте DEMO_ONLY = True и выполните все ячейки. Понадобятся два архива из [папки проекта](https://drive.google.com/drive/folders/1MBOaTv2hmOnyqBFJbPEvAg-m7CeKmXB7). Подключите Диск. Если это другой аккаунт, скопируйте Search_08.zip и ABO_Source_08.zip в корень своего Диска. В локальном Jupyter распакуйте оба архива рядом с блокнотом. На CPU демонстрация использует наши сохранённые веса и заново кодирует фотографии.

**Для обучения** включите GPU и задайте DEMO_ONLY = False. Три независимых запуска используют одинаковые начальные веса ImageNet и разные наборы обучаемых слоёв. Итоги сохраняются в current, контрольная версия остаётся в results. Файлы текущего запуска в Colab нужно сохранить до завершения сессии.""")
code("""DEMO_ONLY = True
import os,sys,shutil,subprocess,zipfile,importlib.util
from pathlib import Path
if 'google.colab' in sys.modules:
    from google.colab import drive, output as colab_output
    colab_output.enable_custom_widget_manager()
    drive.mount('/content/drive')
    root=Path('/content/drive/MyDrive')
    places=[root/'ChatGPT'/'08 Поиск визуально похожих товаров',root/'08 Поиск визуально похожих товаров',root,Path('/content')]
    work=Path('/content/visual_search_08')
    work.mkdir(exist_ok=True)
    for archive in ('Search_08.zip','ABO_Source_08.zip'):
        source=next((d/archive for d in places if (d/archive).is_file()),None)
        if source is None:
            raise FileNotFoundError(f'Скопируйте {archive} из папки проекта в корень Моего диска.')
        local=work/archive
        shutil.copyfile(source,local)
        with zipfile.ZipFile(local) as z:
            z.extractall(work)
    os.chdir(work)
    if str(work) not in sys.path:sys.path.insert(0,str(work))
    for module,package in [('safetensors','safetensors==0.6.2'),('cv2','opencv-python-headless'),('ipywidgets','ipywidgets')]:
        if importlib.util.find_spec(module) is None:
            subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
if not Path('config.json').is_file():raise FileNotFoundError('Запустите Jupyter в папке с распакованным кодом.')
print('Рабочая папка',Path.cwd())""")
for title,body in parts('engine'):
    md("### "+title)
    if title.startswith("Защита"):
        md("""[Amazon Berkeley Objects](https://huggingface.co/datasets/huggingface/amazon-berkeley-objects), images_small, CC BY 4.0. После первичной чистки осталось 8 168 фото 2 110 товаров для дома. Я объединил варианты в 693 группы. Для этого проверил серии, номера моделей, габариты, названия и близость изображений. Скрипт prepare.py распределяет целые группы с seed 42. Для обучения доступны 5 696 фото 1 476 товаров. На валидацию и тест отведено ещё по 317 товаров.

Для сравнения фотографий алгоритм использует только признаки снимков. Названия и категория помогают при подготовке выборок, выборе примера и разборе ошибок. Категории в самом каталоге могут быть широкими. Например, к столам отнесены некоторые тумбы.

У каждого артикула есть основное фото gallery и другой кадр query. Дополнительные виды extra участвуют только в обучении. По SHA-256 проверяется целостность готовых файлов.""")
    if title.startswith("Готовая"):
        md("""Структуру ResNet-18 создаём через torchvision. Вызов weights=None отключает загрузку весов torchvision. При обучении сразу читаем [веса Hugging Face](https://huggingface.co/timm/resnet18.a1_in1k), проверяем ключи и убираем классификатор. Остаточные блоки складывают выход свёрток с короткой ветвью. После усреднения остаётся 512 чисел. В режиме демонстрации читаем уже дообученные параметры.""")
    if title.startswith("Нормализация"):
        md("""В каждом из 36 пакетов за эпоху 41 товар и по два случайных ракурса на товар. Нужный ответ для первого кадра есть второй, для третьего четвёртый и так далее. Самосравнение исключаем. Контрастивная потеря поощряет сходство парных кадров. Другие артикулы в пакете служат отрицательными примерами. Визуально близкая замена тоже может попасть в их число. Поэтому пользу признаков для аналогов проверяем отдельно.""")
    if title.startswith("Обучение"):
        md("""Сравниваем три глубины дообучения. В last обновляется последняя ступень, в two две последние, в all вся сеть. Каждый товар участвует один раз за эпоху. Из 12 эпох сохраняем лучшую по Recall@5 точного артикула на валидации, при равенстве по NDCG@10. Сравнение с исходными весами идёт отдельно.""")
    code(body)
    if title.startswith('Защита'):
        for t,b in parts('fetch_data'):code(b)
        code("""fetch_missing()
catalog=Catalog()
print('Устройство',DEVICE,torch.__version__)
for part,idx in catalog.splits.items():
    print(part,len(idx),'товаров,',sum(r['split']==part for r in catalog.rows),'фото')
print('Причины первоначальной отбраковки кадров',Counter(r['reason'] for r in read_csv(DATA/'removed.csv')))
print('Группы связанных товаров',len({r['family'] for r in catalog.rows}))
print('Основания для объединения',Counter(r['reason'] for r in read_csv(DATA/'relations.csv')))""")
md("""## Как выбираем одну сеть
Для каждой глубины сравниваем признаки исходного фото и усреднение с отражением. Оставляем дообученные варианты с потерей не более 3 процентных пунктов от лучшего Recall@5 по артикулу на валидации. Затем выбираем наибольший NDCG@10 по аналогам. В обучении нет оценок ИИ. При выборе участвует только валидационная разметка.

На каждой части по 30 запросов и 20 фиксированных кандидатов с другими артикулами. Оценки ИИ учитывают силуэт, пропорции, цвет и фактуру. 2 означает близкий аналог, 1 частичное сходство, 0 отсутствие явного сходства. NDCG учитывает порядок и обе положительные оценки. Для Precision и Recall в этих наборах засчитываем только 2. Исключения выводим отдельно.""")
for t,b in parts('evaluation'):
    md('### '+t)
    code(b)
code("""folder=Path('results' if DEMO_ONLY else 'current')
if not DEMO_ONLY:
    train_all(catalog,folder)
    select(catalog,folder)
else:
    print('Показ сохранённой модели. Для обучения задайте DEMO_ONLY = False.')
for r in read_csv(folder/'validation.csv'):
    print(r['name'], 'с отражением' if r['flip']=='True' else 'без отражения',
          f"Recall@5 по артикулу {float(r['recall5']):.1%}, NDCG@10 по аналогам {float(r['analog_ndcg10']):.3f}")
decision=json.loads((folder/'selection.json').read_text())
variants_ru={'last':'последняя ступень','two':'две последние ступени','all':'вся сеть'}
print('Выбрана ResNet-18. Обучалась', variants_ru[decision['name']])
print('Усреднение признаков с отражением', 'да' if decision['flip'] else 'нет')
for run in read_csv(folder/'experiments.csv'):
    if run['name']==decision['name']: print('Сохранена эпоха',run['epoch'])""")
md("""## Проверка на тестовых товарах
Сравниваем с простым методом HSV + HOG, который описывает цвет и направления контуров. Первый вопрос касается порядка похожих товаров. Второй касается узнавания артикула при смене ракурса. Цели проекта заданы для разных метрик.""")
code("""export=Path("demo_run") if DEMO_ONLY else folder
matrix,report=evaluate(catalog,folder,export)
for method in ('baseline','cnn'):
    res=report[method]
    a=res['analogs']
    print(method,'аналоги на наборах из 20 кандидатов')
    for key in ('ndcg10','precision5','recall5'):
        print(key,round(a[key],3),'запросов',a['queries']-a[key+'_excluded'],'исключено',a[key+'_excluded'])
    m=res['all']
    print(f"Тот же товар в пятёрке {m['hits']} из {m['n']}. Recall@5 {m['recall5']:.1%}, Hit@1 {m['hit1']:.1%}, Precision@5 {m['precision5']:.1%}, NDCG@10 {m['ndcg10']:.3f}")
    print('При исключении исходного артикула совпали категории',res['same_category_positions'],'из',res['total_positions'])
delta=report['cnn']['analogs']['ndcg10']-report['baseline']['analogs']['ndcg10']
print('Прирост NDCG@10',round(delta,3),'достигнут порог',delta>=CFG['analog_gain_target'])
print('Цель Recall@5 по артикулу',report['cnn']['all']['recall5']>=CFG['recall_target'])
for k,m in report['cnn']['categories'].items():print(NAMES[k],m['hits'],'из',m['n'])
for k,m in report['stress'].items():print(k,round(100*m['recall5'],1),'%')""")
md("""### Что получает покупатель в первой пятёрке
Дополнительно берём те же 30 тестовых запросов и ищем по всем 316 другим товарам. Для каждого метода проверяем 150 показанных позиций. Оценщик ИИ видел перемешанные карточки без баллов и названий методов. Повторно используем оценки только для тех же пар фото. Если хотя бы одна новая пара не оценена, пропускаем эту дополнительную проверку. Порядок при почти равных баллах может немного отличаться на другом устройстве. Полнота по всему каталогу аналогов неизвестна.""")
code("""from review import assess
direct=None
try:
    direct=assess(export,DATA/'top_ai.csv')
    for name,m in direct.items():
        print(name,'близких',m['close'],'из',m['positions'],'частично похожих',m['partial'],
              'хотя бы один близкий в',m['with_close'],'из',m['queries'],'запросов')
except ValueError as exc:
    print('Дополнительная оценка для этого прогона недоступна.',exc)""")
md("""## Кривые обучения и реальные примеры
Сравниваем одинаковое число запросов из train и validation без отражений. Следите за расхождением кривых. Объект в комнате может уступить по заметности соседнему предмету. Для проверки ограничений сравните обычную выдачу с запросом «Сложный кадр». Баллы показывают косинусное сходство. Они не гарантируют совместимость, цвет, материал или размеры.""")
(_,body),(_,ui)=list(parts('demo'))
code(body)
code("""fig=curves(folder)
fig.savefig(export/'curves.png',dpi=150)
plt.show()
plt.close(fig)
gallery_examples(catalog,matrix,export)
from IPython.display import display,Image as Preview
for sample in [*EXAMPLES,HARD]:
    display(Preview(filename=str(export/f'{sample}.png'),width=1100))""")
md("""## Поиск визуально похожих товаров
Нажмите «Стол». В первых результатах сравните форму столешницы и опору. Затем попробуйте «Стул» и «Сложный кадр». Сначала видны пять других артикулов. Для проверки того же товара снимите флажок. Категория ограничивает только список фотографий запроса. Для ранжирования используются векторы всех карточек. Результаты не зависят от названий. Сеть может ошибаться, особенно на кадрах с несколькими предметами и фотографиях деталей.""")
code(ui+"\ncontrols=interactive(catalog,folder)")
for j,c in enumerate(book.cells):c.id='s08-'+str(j)
nb.validate(book)
nb.write(book,name)
