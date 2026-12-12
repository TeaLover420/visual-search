"""Показ выдачи без доступа к меткам категорий во время ранжирования."""
from evaluation import *
# %% Графики обучения и примеры поиска
import matplotlib.pyplot as plt


def curves(folder):
    fig,axes = plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for color,key in zip(("#787e90","#cc651b","#006a68"),CFG["variants"]):
        rows = read_csv(folder/f"{key}.csv")
        epochs = range(1,len(rows)+1)
        axes[0].plot(epochs,[float(r["val5"])*100 for r in rows],label={"last":"Последняя ступень","two":"Две ступени","all":"Вся сеть"}[key],color=color)
    best = json.loads((folder/"selection.json").read_text())["name"]
    rows = read_csv(folder/f"{best}.csv")
    for key,label,color in [("train5","Обучение","#cc651b"),("val5","Валидация","#006a68")]:
        axes[1].plot(epochs,[float(r[key])*100 for r in rows],label=label,color=color)
    for ax,title in zip(axes,("Валидация по вариантам","Выбранная сеть, по 317 запросов")):
        ax.set(title=title,xlabel="Эпоха",ylabel="Recall@5, %",ylim=(45,90))
        ax.grid(axis="y",alpha=0.2)
        ax.legend(loc="lower right")
    return fig


EXAMPLES = ["B073P39KQP","B000W99MMG","B071W5V75T","B073P3NK7T","B07B4SCBPS"]


def show_row(c, i, similarities, hide=False):
    """Выводим фотографии из исходного каталога. Подпись содержит итоговый косинус."""
    indices = c.splits["test"]
    places = top_five(similarities,i,hide)
    fig,axes = plt.subplots(1,6,figsize=(14,3),layout="constrained")
    for k,(ax,j) in enumerate(zip(axes,[i,*places])):
        data = c.rows[indices[j,int(k>0)]]
        title = "Запрос" if not k else f"{k}. {similarities[j]:.3f}"
        with Image.open(DATA/data["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{title}   {NAMES[data['category']]}\n{data['sku']}",
                     fontsize=10,color="#00706b" if k and i==j else "#182733")
        ax.axis("off")
    rank = int(np.where(np.argsort(-similarities,kind="stable")==i)[0][0]+1)
    fig.suptitle("Другие артикулы" if hide else f"Место искомого товара в каталоге из 317 карточек — {rank}")
    return fig


def gallery_examples(c, matrix, export):
    codes = [c.rows[q]["sku"] for q,g in c.splits["test"]]
    for code in EXAMPLES:
        i = codes.index(code)
        fig = show_row(c,i,matrix[i])
        fig.savefig(export/f"{code}.png",dpi=145,bbox_inches="tight")
        plt.close(fig)


# %% Интерактивный поиск
def interactive(c, folder):
    """Категория помогает выбрать запрос. В поиске участвуют все 317 карточек."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    chosen = json.loads((folder/"selection.json").read_text())
    net = restore(c,folder/(chosen["name"]+".pt"))
    indices = c.splits["test"]
    gallery = encode(net,c.x[indices[:,1]],chosen["flip"])
    codes = [c.rows[q]["sku"] for q,g in indices]
    kind = w.Dropdown(options=[(v,k) for k,v in NAMES.items()],description="Фото")
    sku = w.Dropdown(description="Артикул")
    hide = w.Checkbox(value=False,description="Скрыть тот же артикул",indent=False)
    area = w.Output()

    def refresh(change=None):
        if sku.value is None:
            return
        i = codes.index(sku.value)
        query = encode(net,c.x[indices[i,0]].unsqueeze(0),chosen["flip"])
        similarities = (query @ gallery.T)[0].cpu().numpy()
        with area:
            clear_output(wait=True)
            fig = show_row(c,i,similarities,hide.value)
            display(fig)
            plt.close(fig)

    def options(change=None):
        items = [codes[j] for j,(q,g) in enumerate(indices) if c.rows[q]["category"]==kind.value]
        sku.options = sorted(items,key=lambda k: (EXAMPLES.index(k) if k in EXAMPLES else len(EXAMPLES),k))
        sku.value = sku.options[0]

    options()
    kind.observe(options,names="value")
    sku.observe(refresh,names="value")
    hide.observe(refresh,names="value")
    display(w.VBox([kind,sku,hide,area]))
    refresh()
    return kind,sku,hide

