import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from translate import SYSTEMS
NAMES = ("Google", "Яндекс")
COLORS = ("#2458A7", "#C75226")


def panel(title, subtitle):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=.12, right=.95, top=.77, bottom=.17)
    fig.text(.09, .90, title, size=17, weight="bold", color="#16324A")
    fig.text(.09, .83, subtitle, size=11, color="#475F70")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EC")
    return fig, ax


def corpus_plot(table, out):
    fig, ax = panel("Объём статей", f"Документов: {len(table)}  •  Номер соответствует папке статьи")
    x = np.arange(len(table))
    ax.bar(x-.19,table.en,.37,label="Английский оригинал",color=COLORS[0])
    if table.ru.any():
        ax.bar(x+.19,table.ru,.37,label="Русский эталон",color=COLORS[1])
    ax.set_xticks(x,[s.split("_")[0][:8] for s in table.document])
    ax.set(xlabel="Статья", ylabel="Количество слов",ylim=(0,table[["en","ru"]].max().max()*1.35))
    ax.legend(frameon=False, loc="upper center",ncol=2)
    fig.savefig(out/"corpus.png", dpi=170)
    plt.close(fig)


def draw(df, out):
    files = []
    for mode, group in df.groupby("mode"):
        label = "Русский эталон" if mode == "reference" else "Обратный перевод"
        for col, name, limit in [("bleu", "BLEU", 100), ("cosine", "Косинус TF-IDF", 1),
                                 ("term_coverage", "Покрытие терминов", 1),
                                 ("mattr50", "Лексическое разнообразие MATTR", 1)]:
            data = group.pivot(index="document", columns="system", values=col)[list(SYSTEMS)].dropna()
            if data.empty:
                continue
            desc = f"{label}  •  Документов: {len(data)}"
            fig, ax = panel(name, desc + "  •  Среднее по документам")
            bars = ax.bar(NAMES, data.mean(), width=.45, color=COLORS)
            ax.bar_label(bars, fmt="%.3f", padding=8, fontsize=12)
            ax.set_ylim(0, limit*1.12)
            filename = f"{mode}_{col}.png"
            fig.savefig(out/filename, dpi=170)
            plt.close(fig)
            files.append(filename)
            if len(data) > 1:
                fig, ax = panel(name + " по статьям", desc)
                x = np.arange(len(data))
                for i, system in enumerate(SYSTEMS):
                    ax.bar(x+(i-.5)*.39,data[system],.38,color=COLORS[i],label=NAMES[i])
                ax.set_xticks(x,[k.split("_")[0][:8] for k in data.index])
                ax.set_ylim(0, max(data.max().max()*1.25,limit*.12))
                ax.set_xlabel("Номер статьи")
                ax.legend(frameon=False,loc="upper center",ncol=2)
                filename = f"{mode}_{col}_articles.png"
                fig.savefig(out/filename,dpi=170)
                plt.close(fig)
                files.append(filename)
            if len(data) < 5 or col not in ("bleu", "cosine"):
                continue
            fig, ax = panel(f"Доля документов с оценкой не ниже порога", desc)
            for s, title, color, style in zip(SYSTEMS, NAMES, COLORS, ["-", "--"]):
                scores = np.sort(data[s].clip(0, limit))
                thresholds = np.unique(np.r_[0, scores, limit])
                share = 1 - np.searchsorted(scores, thresholds, side="left") / len(scores)
                ax.step(thresholds, share, where="pre", lw=2.4, ls=style, label=title, color=color)
            ax.set(xlim=(0, limit), ylim=(-.015, 1.035), xlabel=f"Порог по метрике «{name}»", ylabel="Доля документов")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(frameon=False, loc="upper right")
            filename = f"{mode}_{col}_curves.png"
            fig.savefig(out/filename, dpi=170)
            plt.close(fig)
            files.append(filename)
    return files
