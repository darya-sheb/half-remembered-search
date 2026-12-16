"""Build the two reviewable analysis notebooks; execute them separately."""
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parent


def md(source):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    return nbf.v4.new_code_cell(dedent(source).strip())


SETUP = '''
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display

REPO = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "src/tot_search").exists())
sys.path[:0] = [str(REPO / "src"), str(REPO / "notebooks")]
from analysis_tools import (read_json, write_json, quality_from_ranks,
                            paired_comparison, run_max_df, summarize_runs, corpus_audit)
DATA = REPO / "notebooks/analysis_data"
FIGURES = REPO / "storage/analysis/figures"
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

def table(headers, rows):
    esc = lambda value: html.escape(str(value))
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows)
    display(HTML(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))

def figure(fig, name):
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    display(Image(filename=str(FIGURES / f"{name}.png")))
    plt.close(fig)
'''


def max_df_notebook():
    cells = [md('''
        # Чувствительность BM25 к max_df: пилот и 500k

        Проверяем гипотезу: **порог 0.03 даёт приемлемое качество при меньшей стоимости поиска**.
        Параметр удаляет из запроса слова с document frequency выше `max_df × N`.
        Индекс и формула BM25 сохраняются. `1.0` — контроль без этого фильтра.

        Здесь два разных объёма оценки: **пилот, 10 000 статей, все 536 dev3** и
        **500 000 статей, фиксированная подвыборка 128 dev3**. Сравнение между корпусами
        дополнительно делается на одинаковых 128 запросах. Test не используется.

        Сохранённые JSON рядом с ноутбуком позволяют прочитать и пересчитать таблицы,
        интервалы и графики без скачивания корпусов. Параметры ниже по умолчанию оставляют
        поиск выключенным. Все результаты — BM25 по исходному запросу, top-100; вывод об
        итоговом гибриде требует отдельной оценки.
    '''), code(SETUP), code('''
        # Включать только при наличии локальных corpus/ и database/.
        RECOMPUTE_PILOT = False
        RECOMPUTE_FULL = False
        PILOT_DFS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075,
                     0.1, 0.125, 0.15, 0.2, 0.3, 1.0]
        FULL_DFS = [0.01, 0.03, 0.05, 0.1]
        FULL_SAMPLE_SIZE = 128  # None — все dev3; для этого используйте новый LOG.

        if RECOMPUTE_PILOT:
            log = REPO / "storage/analysis/notebook_pilot/paired.jsonl"
            run_max_df(REPO / "storage/pilot", log, PILOT_DFS)
            summarize_runs(REPO / "storage/pilot", log, DATA / "max_df_pilot.json",
                           expected_dfs=PILOT_DFS,
                           baseline=REPO / "storage/runs/pilot-bm25/run.jsonl")
        if RECOMPUTE_FULL:
            log = REPO / "storage/analysis/notebook_full/paired.jsonl"
            run_max_df(REPO / "storage/full_500k_v1", log, FULL_DFS,
                       sample_size=FULL_SAMPLE_SIZE)
            summarize_runs(REPO / "storage/full_500k_v1", log, DATA / "max_df_full_128.json",
                           expected_dfs=FULL_DFS, sample_size=FULL_SAMPLE_SIZE,
                           baseline=REPO / "storage/runs/full-bm25/run.jsonl")

        pilot = read_json(DATA / "max_df_pilot.json")
        full = read_json(DATA / "max_df_full_128.json")
        for snapshot in (pilot, full):
            assert snapshot["split"] == "dev3" and snapshot["k"] == 100
            assert snapshot["baseline_identical_queries"] == snapshot["queries"]
            for df, ranks in snapshot["ranks"].items():
                assert len(ranks) == snapshot["queries"]
                for metric, value in quality_from_ranks(ranks).items():
                    assert np.isclose(value, snapshot["results"][df][metric])
        table(["Корпус", "Статьи", "Запросы", "Порогов", "Совпало с E0 при 0.03"],
              [[s["corpus"], s["docs"], s["queries"], len(s["results"]),
                s["baseline_identical_queries"]] for s in (pilot, full)])
    '''), md('''
        Выбор 128 запросов фиксирован **до анализа выдач**: наименьшие SHA-256 от
        `max-df:42:{query_id}`. Для пилота используется весь dev3. Времена измерены
        после одного прогрева, один поток, без кэша выдач. Порядок настроек циклически
        меняется между запросами. Часть точек пилота взята из первого прогона, новые
        точки измерены отдельным пакетом; времена здесь диагностические.

        Результат `0.03` побитово совпал по спискам ID с соответствующим сохранённым E0
        для каждого измеренного запроса. JSON содержит SHA-256 корпуса, запросов,
        разметки dev3, реализации BM25 и локального подробного лога.
    '''), code('''
        dfs = sorted(pilot["results"], key=float)
        table(["max_df", "MRR@10", "Success@10", "Success@100", "p50, мс", "p95, мс", "Удалено слов"],
              [[df, f"{r['MRR@10']:.4f}", f"{r['Success@10']:.2%}", f"{r['Success@100']:.2%}",
                f"{r['latency_ms']['p50']:.1f}", f"{r['latency_ms']['p95']:.1f}", r["excluded_terms"]]
               for df in dfs for r in [pilot["results"][df]]])
        best = max(dfs, key=lambda df: pilot["results"][df]["MRR@10"])
        best_recall = max(dfs, key=lambda df: pilot["results"][df]["Success@100"])
        display(Markdown(f"На этой сетке пилота максимум MRR@10 у **{best}**: "
                         f"**{pilot['results'][best]['MRR@10']:.4f}**. "
                         f"Максимум Success@100 у **{best_recall}**: "
                         f"**{pilot['results'][best_recall]['Success@100']:.2%}**."))
    '''), code('''
        x = [float(df) for df in dfs]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        for ax, metric in zip(axes[:2], ("MRR@10", "Success@100")):
            ax.plot(x, [pilot["results"][df][metric] for df in dfs], "o-", color="#147d92")
            ax.set_ylabel(metric)
            ax.axvline(.03, color="#ac5367", linestyle="--", label="0.03")
            ax.legend(frameon=False)
        axes[2].plot(x, [pilot["results"][df]["latency_ms"]["p50"] for df in dfs], "o-", color="#6c57a6")
        axes[2].set_ylabel("Медианное время, мс")
        axes[2].set_yscale("log")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_xlabel("max_df")
            ax.grid(alpha=.2)
        fig.suptitle("Пилот: 10 000 статей, все 536 запросов dev3")
        figure(fig, "max_df_pilot_curve")
    '''), md('''
        Разница качества считается **попарно по query_id**. 95% интервалы — percentile
        bootstrap, 10 000 перевыборок запросов, seed 42. Это номинальные интервалы:
        коррекции за просмотр нескольких порогов нет. Максимум сетки выбран на тех же
        данных, поэтому его качество является результатом подбора на dev3.
    '''), code('''
        comparisons = pilot["paired_comparisons_vs_0_03"]
        # Два ключевых интервала действительно пересчитываются из сохранённых рангов.
        for df in ("0.05", "0.1"):
            fresh = paired_comparison(pilot["ranks"]["0.03"], pilot["ranks"][df])
            for metric in fresh:
                assert np.isclose(fresh[metric]["delta"], comparisons[df][metric]["delta"])
                assert np.allclose(fresh[metric]["paired_bootstrap_ci95"],
                                   comparisons[df][metric]["paired_bootstrap_ci95"])
        table(["max_df", "ΔMRR@10 к 0.03", "95% интервал", "Лучше / хуже по MRR", "ΔSuccess@100, п.п."],
              [[df, f"{c['MRR@10']['delta']:+.4f}",
                f"[{c['MRR@10']['paired_bootstrap_ci95'][0]:+.4f}; {c['MRR@10']['paired_bootstrap_ci95'][1]:+.4f}]",
                f"{c['MRR@10']['improved']} / {c['MRR@10']['worsened']}",
                f"{100*c['Success@100']['delta']:+.2f}"]
               for df in dfs if df != "0.03" for c in [comparisons[df]]])
        c = comparisons[best]["MRR@10"]
        display(Markdown(f"Выигрыш лучшей точки относительно 0.03: **{c['delta']:+.4f} MRR@10**, "
                         f"номинальный 95% интервал **[{c['paired_bootstrap_ci95'][0]:+.4f}; "
                         f"{c['paired_bootstrap_ci95'][1]:+.4f}]**."))
        # Насколько различаются близкие к максимуму точки между собой?
        near_best = {df: paired_comparison(pilot["ranks"]["0.05"], pilot["ranks"][df])
                     for df in ("0.06", "0.075", "0.1")}
        table(["Сравнение с 0.05", "ΔMRR@10", "Номинальный 95% интервал", "Отношение p50 к 0.05"],
              [[df, f"{r['MRR@10']['delta']:+.4f}",
                str([round(v,4) for v in r['MRR@10']['paired_bootstrap_ci95']]),
                f"{pilot['results'][df]['latency_ms']['p50']/pilot['results']['0.05']['latency_ms']['p50']:.2f}"]
               for df,r in near_best.items()])
    '''), code('''
        fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
        ax.plot(x, [pilot["results"][df]["kept_words_mean"] for df in dfs], "o-", label="После фильтра")
        ax.axhline(pilot["results"]["1.0"]["unique_words_mean"], color="gray", linestyle=":", label="До фильтра")
        ax.axvline(.03, color="#ac5367", linestyle="--")
        ax.set(xscale="log", xlabel="max_df", ylabel="Среднее число уникальных слов в запросе")
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        figure(fig, "max_df_retained_words")
        table(["max_df", "Исключено словаря", "Удалено слов запроса", "Осталось в среднем", "Пустых после фильтра"],
              [[df, r["excluded_terms"], f"{r['removed_fraction']:.1%}", f"{r['kept_words_mean']:.1f}", r["empty_after_filter"]]
               for df in ("0.03", best, "1.0") for r in [pilot["results"][df]]])
    '''), md('''
        **Проверка переноса на 500k.** Ниже одинаковые 128 запросов, одинаковые пороги
        и исходные тексты запросов. Так устраняется разница состава запросов.
        Полная пилотная сетка выше не превращается в полную сетку 500k: для последнего
        сохранены только четыре реально измеренные точки.
    '''), code('''
        shared_qids = set(full["query_ids"])
        assert shared_qids <= set(pilot["query_ids"])
        common = sorted(set(full["results"]) & set(pilot["results"]), key=float)
        matched = {"pilot": {}, "500k": {}}
        for df in common:
            matched["pilot"][df] = quality_from_ranks({q: pilot["ranks"][df][q] for q in shared_qids})
            matched["500k"][df] = quality_from_ranks(full["ranks"][df])
        table(["max_df", "MRR@10, пилот / 128", "MRR@10, 500k / 128", "Success@100, пилот", "Success@100, 500k"],
              [[df, f"{matched['pilot'][df]['MRR@10']:.4f}", f"{matched['500k'][df]['MRR@10']:.4f}",
                f"{matched['pilot'][df]['Success@100']:.2%}", f"{matched['500k'][df]['Success@100']:.2%}"] for df in common])
        fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
        for name, scores in matched.items():
            ax.plot([float(d) for d in common], [scores[d]["MRR@10"] for d in common], "o-", label=name)
        ax.set(xlabel="max_df", ylabel="MRR@10", title="Одинаковые 128 запросов dev3")
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        figure(fig, "max_df_matched_corpora")
    '''), code('''
        table(["max_df, 500k / 128", "MRR@10", "Success@100", "ΔMRR к 0.03", "95% интервал Δ"],
              [[df, f"{r['MRR@10']:.4f}", f"{r['Success@100']:.2%}",
                "—" if df == "0.03" else f"{full['paired_comparisons_vs_0_03'][df]['MRR@10']['delta']:+.4f}",
                "—" if df == "0.03" else str([round(v,4) for v in full['paired_comparisons_vs_0_03'][df]['MRR@10']['paired_bootstrap_ci95']])]
               for df in common for r in [full["results"][df]]])
        ref = full["reference_baseline_full_dev3"]
        table(["Бейзлайн 500k, max_df=0.03", "Запросов", "MRR@10", "Success@100"],
              [["Подвыборка", full["queries"], f"{full['results']['0.03']['MRR@10']:.4f}", f"{full['results']['0.03']['Success@100']:.2%}"],
               ["Все dev3, сохранённый E0", ref["queries"], f"{ref['MRR@10']:.4f}", f"{ref['Success@100']:.2%}"]])
    '''), md('''
        **Вывод.** На пилоте `0.03` заметно уступает более мягким порогам по качеству.
        Область `0.05–0.10` — рабочие кандидаты этой сетки. Точный максимум MRR и
        максимум Success@100 могут различаться; подбирать параметр нужно под цель поиска.

        Подвыборка 128 запросов 500k оказалась легче полного dev3 по MRR при `0.03`.
        Поэтому её абсолютные метрики не заменяют оценку всех 536 запросов.
        Небольшой выигрыш `0.05` на 500k имеет интервал, включающий ноль. Пилот помогает
        найти кандидатов, но выбор порога для 500k и гибрида требует полного dev3 целевого
        режима. Полностью открытый фильтр `1.0` также не гарантирует лучшего качества.

        Проверка состава корпуса, причин смещения пилота и переноса сложности —
        в [07_corpus_representativeness.ipynb](07_corpus_representativeness.ipynb).
    ''')]
    return cells


def corpus_notebook():
    return [md('''
        # Аудит корпуса: релевантность, отбор и репрезентативность

        Разделяем три проверяемых свойства: **пригодность для ToT**, **сходство
        распределений документов** и **переносимость сложности поиска**.
        Полное совпадение по всем возможным свойствам конечной выборкой доказать нельзя.
        Ниже приведены точные проверки конструкции, измеримые эффекты и границы выводов.

        `full` в проекте — **500 000 статей**; исходный официальный корпус содержит
        **6 407 814 страниц**. Пилот содержит **10 000** статей. Источники:
        [официальные guidelines](https://trec-tot.github.io/guidelines),
        [релиз данных](https://zenodo.org/records/15356599),
        [IR Datasets](https://ir-datasets.com/trec-tot.html#trec-tot/2025).
        Сведения сверены 14 декабря 2026.

        ToT — known-item retrieval: по неточному описанию нужно найти целевую страницу
        Wikipedia. Официальный dev3 объединяет фильмы, знаменитостей и достопримечательности;
        он сам по себе не является выборкой всех возможных пользовательских тем.
        [Определение задачи и состав dev3](https://trec-tot.github.io/guidelines).
    '''), code(SETUP), code('''
        RECOMPUTE = False
        VERIFY_ORIGINAL_IDS = True  # Требует полностью скачанного официального offsets.
        OFFSETS = REPO / "storage/analysis/corpus_audit/raw/trec-tot-2025-offsets.jsonl.gz"
        if RECOMPUTE:
            corpus_audit(REPO / "storage/full_500k_v1", REPO / "storage/pilot",
                         OFFSETS if VERIFY_ORIGINAL_IDS else None, DATA / "corpus_audit.json")
        audit = read_json(DATA / "corpus_audit.json")
        integrity = audit["integrity"]
        table(["Проверка", "Результат"], [[k,v] for k,v in integrity.items()])
        assert integrity["full_id_hash_matches"] and integrity["pilot_id_hash_matches"]
        assert integrity["pilot_is_subset"] and integrity["exact_pilot_selection"]
        assert integrity["dev3_queries_identical"] and integrity["dev3_qrels_identical"]
        assert not integrity["text_mismatch_ids"]
    '''), md('''
        Проверены уникальность ID, хеши наборов, включение пилота в 500k и полное совпадение
        **title, url, text** для каждой статьи пилота. Наборы запросов и положительная
        разметка dev3 между срезами совпадают. Покрытие ниже означает наличие размеченных
        целевых страниц; оно не измеряет качество поиска и не доказывает репрезентативность.
    '''), code('''
        cov = audit["coverage"]
        table(["Срез", "Документов", "Запросов dev3", "Целевых страниц dev3", "Покрытие", "Доля dev3 gold", "Фон без всей положительной разметки"],
              [[name, r["docs"], r["dev3_queries"], r["dev3_gold_docs"], f"{r['dev3_coverage']:.1%}",
                f"{r['dev3_gold_fraction']:.4%}", r["background_docs"]] for name,r in cov.items()])
        enrichment = cov["pilot"]["dev3_gold_fraction"] / cov["full_500k_v1"]["dev3_gold_fraction"]
        display(Markdown(f"Доля dev3 gold в пилоте увеличена в **{enrichment:.0f} раз**. "
                         "Пилот в целом не является простой случайной выборкой из 500k."))
        fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
        labels = ["pilot / 10k", "full / 500k"]
        heights = [100*cov[n]["dev3_gold_fraction"] for n in ("pilot","full_500k_v1")]
        bars = ax.bar(labels, heights, color=["#ac5367", "#147d92"], width=.5)
        ax.bar_label(bars, labels=[f"{v:.3f}%" for v in heights], padding=4)
        ax.set(ylabel="Доля размеченных целевых страниц dev3, %", ylim=(0,max(heights)*1.2))
        figure(fig, "corpus_gold_enrichment")
    '''), md('''
        Алгоритм отбора в репозитории: все положительно размеченные страницы включаются
        принудительно; остальные берутся по наименьшему `SHA256(seed:doc_id)`, seed 42.
        Для 500k использованы положительные dev3 **и test**; для пилота — только dev3.
        Это зависимый от разметки дизайн корпуса. Здесь test qrels нужны исключительно
        для аудита уже существующего отбора: подбор max_df и оценка поиска используют dev3.

        При допущении равномерности SHA-256 фоновый отбор не использует текст, длину или
        тему. Детерминированность позволяет проверить список ID в точности; сама по себе
        она не является доказательством статистической случайности.
    '''), code('''
        import inspect
        from tot_search.data.sampling import select_ids
        print(inspect.getsource(select_ids))
        source = audit["original_id_audit"]
        table(["Проверка отбора из официальных ID", "Результат"], list(source.items()))
        if source["status"] == "verified":
            assert source["exact_selection_match"]
            assert source["original_entries"] == 6_407_814
            assert source["offsets_md5"] == audit["sources"]["offsets_md5"]
    '''), md('''
        **Проверка по официальным исходным ID выполнена.** Сверен MD5 offsets,
        заново пройдены все 6 407 814 ID и воспроизведён отбор с исходной разметкой
        и seed. Все 500 000 ID совпали в точности, пропусков и лишних ID нет.

        Прямое сравнение 500k с исходным корпусом — в
        [08_full_corpus_validation.ipynb](08_full_corpus_validation.ipynb):
        перепись размеров всех сжатых записей и независимая контрольная выборка
        настоящих текстов из официального архива. Полный архив на 9 ГБ повторно
        не скачивался: отдельные статьи прочитаны по проверенным HTTP byte ranges.
    '''), code('''
        design = audit["sampling_design"]
        table(["Свойство дизайна 500k → 6.4M", "Значение"],
              [["Принудительная размеченная страта в 500k", f"{design['full_labeled_fraction']:.4%}"],
               ["Та же страта в исходных ID", f"{design['original_labeled_fraction']:.4%}"],
               ["Доля выборки среди фона", f"{design['background_sampling_fraction']:.3%}"],
               ["Макс. смещение доли бинарного признака из-за этой страты, п.п.", f"{100*design['max_binary_feature_bias_from_forced_gold']:.3f}"],
               ["Ориентир 95% случайной погрешности одной фоновой доли, ±п.п.", f"{100*design['worst_case_srs_margin95']:.3f}"]])
    '''), md('''
        Последние две строки — свойство дизайна, а не измерение качества. Граница смещения
        получается из разницы весов принудительной страты: для бинарного признака
        `|bias| ≤ |w_gold(sample) − w_gold(population)|` при несмещённом отборе фона.
        Ориентир случайной погрешности равен `1.96 × sqrt(0.25/n × (N−n)/(N−1))`.
        Он относится к одной заранее выбранной доле при модели простой случайной выборки;
        не является одновременной гарантией всех признаков или метрик ранжирования.
    '''), md('''
        **Распределения документов.** Проверяем длину текста, длину заголовка и число
        переводов строки как воспроизводимые характеристики структуры. Отдельно берём
        фон, исключив **все** положительно размеченные страницы из обоих срезов.

        Пилот вложен в 500k, поэтому обычный KS p-value для двух независимых выборок здесь
        не используется. Вычисляется точное расстояние эмпирических CDF с учётом совпадающих
        значений. Ориентир — 1000 случайных выборок такого же размера **без возвращения**
        из соответствующей конечной популяции, seed 42. Маленький эффект на этих признаках
        поддерживает ограниченный вывод о сходстве; отсутствие отклонения не доказывает
        эквивалентность корпусов по всем свойствам.
    '''), code('''
        rows = []
        for feature, variants in audit["distributions"].items():
            for group, d in variants.items():
                rows.append([feature, group, d["sample_n"], f"{d['ks_distance']:.4f}",
                             f"{d['random_sample_ks_p95']:.4f}", f"{d['randomization_tail_probability']:.3f}",
                             f"{d['sample_quantiles']['0.5']:.0f} / {d['population_quantiles']['0.5']:.0f}",
                             f"{d['sample_quantiles']['0.95']:.0f} / {d['population_quantiles']['0.95']:.0f}"])
        table(["Признак", "Состав", "n пилота", "KS", "SRS: p95 KS", "Доля null ≥ KS", "Медианы пилот / full", "p95 пилот / full"], rows)
        whole = audit["distributions"]["text_chars"]["whole"]
        bg = audit["distributions"]["text_chars"]["background"]
        display(Markdown(f"Для длины текста: весь пилот KS=**{whole['ks_distance']:.4f}**, "
                         f"ориентир случайного отбора p95=**{whole['random_sample_ks_p95']:.4f}**. "
                         f"После исключения размеченных страниц KS=**{bg['ks_distance']:.4f}** "
                         f"при ориентире **{bg['random_sample_ks_p95']:.4f}**. "
                         "Сходство по этому признаку подтверждается именно для фона."))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
        for ax, group in zip(axes, ("whole", "background")):
            d = audit["distributions"]["text_chars"][group]
            for name, label in (("sample_cdf", "Пилот"), ("population_cdf", "500k")):
                points = np.array(d[name])
                ax.plot(points[:,0], points[:,1], label=label)
            ax.set(xscale="log", xlabel="Длина текста, символы", ylabel="Доля документов ≤ x",
                   title="Все статьи" if group == "whole" else "Фон без размеченных страниц")
            ax.legend(frameon=False)
            ax.grid(alpha=.2)
        figure(fig, "corpus_length_cdf")
    '''), md('''
        **Лексические индикаторы тематики.** Фиксированные словари проверяются в первых
        2000 символах текста, регистр игнорируется, сопоставляются целые латинские слова.
        Индикаторы пересекаются: одна статья может попасть в несколько групп. Это
        диагностические прокси, а не размеченные домены или обученная тематическая модель.
        Они позволяют проверить конкретные тематические тенденции, не выдавая их за
        доказательство семантической эквивалентности.
    '''), code('''
        proxies = audit["thematic_proxies"]
        table(["Индикатор", "Ключевые слова", "Пилот", "500k", "Δ, п.п.", "Δ фона, п.п.", "SRS фона: ±95%, п.п."],
              [[r["group"], ", ".join(r["keywords"]), f"{r['pilot']:.2%}", f"{r['full']:.2%}",
                f"{100*r['difference']:+.2f}", f"{100*r['background_difference']:+.2f}",
                f"{100*r['background_srs_reference_margin95']:.2f}"] for r in proxies])
        within = sum(abs(r["background_difference"]) <= r["background_srs_reference_margin95"] for r in proxies)
        display(Markdown(f"Максимальный модуль сдвига фона: "
                         f"**{100*max(abs(r['background_difference']) for r in proxies):.3f} п.п.**; "
                         f"**{within}/{len(proxies)}** индикаторов внутри своего ориентира ±1.96SE. "
                         "Вывод ограничен этими семью индикаторами."))
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        y = np.arange(len(proxies))
        ax.barh(y-.18, [100*r["difference"] for r in proxies], height=.32, label="Все статьи", color="#ac5367")
        ax.barh(y+.18, [100*r["background_difference"] for r in proxies], height=.32, label="Фон", color="#147d92")
        ax.set_yticks(y, [r["group"] for r in proxies])
        ax.set_xlabel("Доля в пилоте минус доля в 500k, п.п.")
        ax.axvline(0, color="gray", linewidth=.8)
        ax.legend(frameon=False)
        figure(fig, "corpus_thematic_proxies")
    '''), code('''
        lex = audit["lexical"]
        scatter = lex["scatter"]
        fig, ax = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
        ax.scatter([r["full_fraction"] for r in scatter], [r["pilot_fraction"] for r in scatter],
                   s=10, alpha=.35, color="#147d92")
        ax.plot([.001,1], [.001,1], "--", color="gray", linewidth=1)
        ax.set(xscale="log", yscale="log", xlabel="Document frequency / N, 500k",
               ylabel="Document frequency / N, пилот", title="Лексический профиль всего корпуса")
        figure(fig, "corpus_document_frequency")
        table(["Слово", "DF, пилот", "DF, 500k", "Доля пилота", "Доля 500k", "Δ, п.п."],
              [[r["term"], r["pilot_df"], r["full_df"], f"{r['pilot_fraction']:.2%}",
                f"{r['full_fraction']:.2%}", f"{100*r['difference']:+.2f}"]
               for r in lex["worst_terms"][:12]])
        print("Слов с DF ≥ 1000 в 500k:", lex["terms"])
        print("Средняя абсолютная разница долей:", round(100*lex["mean_absolute_df_difference"],3), "п.п.")
    '''), md('''
        **Сложность поиска проверяется отдельно.** Одинаковые 536 запросов dev3, один
        и тот же BM25, `max_df=0.03`, top-100. Корпуса содержат все целевые страницы.
        Изменяется число и состав конкурирующих документов, а также статистика DF.
        Разница ниже вычислена попарно по запросам. Интервалы описывают вариацию по
        dev3, а не случайность нового seed корпуса или поведение реальных пользователей.
    '''), code('''
        retrieval = audit["retrieval_transfer"]
        table(["Метрика", "Пилот / 536", "500k / 536", "Δ full − pilot", "95% интервал Δ"],
              [[m, f"{retrieval['pilot'][m]:.4f}", f"{retrieval['full'][m]:.4f}",
                f"{r['delta']:+.4f}", str([round(v,4) for v in r['paired_bootstrap_ci95']])]
               for m,r in retrieval["full_minus_pilot"].items()])
        fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
        metrics = list(retrieval["pilot"])
        pos = np.arange(len(metrics))
        ax.bar(pos-.18, [retrieval["pilot"][m] for m in metrics], .34, label="Пилот", color="#ac5367")
        ax.bar(pos+.18, [retrieval["full"][m] for m in metrics], .34, label="500k", color="#147d92")
        ax.set_xticks(pos, metrics)
        ax.set_ylim(0,1)
        ax.legend(frameon=False)
        figure(fig, "corpus_retrieval_difficulty")
    '''), md('''
        **Что подтверждено.** Корпус соответствует официальной known-item задаче;
        все размеченные dev3 ответы доступны. Пилот — точное подмножество 500k с
        идентичными документами и запросами. Отбор ID пилота в точности воспроизведён
        по локальным 500k. Характеристики фона
        проверены количественно, с конечнопопуляционным ориентиром случайного отбора.

        **Границы вывода.** В пилоте принудительно повышена доля целевых страниц.
        Пилот в целом не репрезентирует 500k по смеси gold/background и сложности
        ранжирования. Сходство некоторых фоновых признаков не делает его заменой
        итоговой оценки на 500k. Состав 500k независимо восстановлен по всем официальным
        исходным ID. Его прямое эмпирическое сравнение с исходным корпусом и границы
        подтверждённого сходства приведены в отдельном ноутбуке 08.
        Оценка на уменьшенном наборе конкурентов остаётся условной оценкой.

        Все выводы относятся к одному seed и этому benchmark. Релевантность берётся
        из официальных qrels и не является независимой повторной ручной разметкой.
        Test gold повлиял на исходную конструкцию 500k — это явно раскрыто, хотя
        test-поиск и настройка по test в этих экспериментах не выполняются.

        Практическая роль пилота: проверка работоспособности и поиск кандидатов для
        дальнейшей оценки. Качество и параметры итогового поиска проверяются на полном
        dev3 целевого 500k. Сетка max_df и её перенос —
        [06_max_df_analysis.ipynb](06_max_df_analysis.ipynb).
    ''')]


def full_corpus_notebook():
    return [md('''
        # Независимая проверка 500k относительно исходных 6.4 млн статей

        **Цель:** эмпирически проверить 500k относительно оригинального корпуса,
        а не переносить вывод о пилоте. Здесь используется официальный архив
        [TREC ToT 2025](https://trec-tot.github.io/guidelines),
        [данные и offsets](https://zenodo.org/records/15356599).

        Выполнены две независимые проверки: **перепись всех 6 407 814 ID и размеров
        сжатых записей** и **случайная контрольная выборка 24 576 настоящих текстов**.
        Контроль выбирается независимо от seed 42, использованного при построении 500k.

        Практические допуски зафиксированы в скрипте до чтения контрольных текстов:
        1 п.п. максимальной разницы CDF размеров записей, 3 п.п. для структурных
        текстовых признаков на квантильной сетке, 2 п.п. для долей тематических прокси.
        Критерий подтверждения для оценок с неопределённостью: весь скорректированный
        интервал или верхняя граница расстояния находятся внутри допуска.
    '''), code(SETUP), code('''
        # False: использовать сохранённые результаты; сеть и большой корпус не нужны.
        RECOMPUTE = False
        if RECOMPUTE:
            import subprocess
            command = [sys.executable, str(REPO / "notebooks/validate_full_corpus.py")]
            subprocess.run(command + ["census"], check=True, cwd=REPO)
            subprocess.run(command + ["texts"], check=True, cwd=REPO)
        result = read_json(DATA / "full_corpus_validation.json")
        source = result["source_census"]
        assert source["status"] == "verified" and source["exact_selection_match"]
        assert source["original_entries"] == 6_407_814 and source["selected_count"] == 500_000
        assert not result["source_copy_check"]["mismatches"]
        table(["Проверка", "Результат"],
              [["MD5 официального offsets", source["offsets_md5"]],
               ["Исходных ID проверено", source["original_entries"]],
               ["500k в точности совпал с восстановленным отбором", source["exact_selection_match"]],
               ["Пропущенных / лишних ID", f"{source['missing']} / {source['extra']}"],
               ["Независимых контрольных блоков", result["control_blocks"]],
               ["Настоящих исходных текстов прочитано", result["control_docs"]],
               ["Совпавших копий в пересечении контроля и 500k", result["source_copy_check"]["overlapping_documents"]],
               ["Несовпадений текстов в пересечении", len(result["source_copy_check"]["mismatches"])]])
    '''), md('''
        **Как получены исходные данные.** Offsets содержит начало и конец каждой
        отдельно gzip-сжатой статьи. Сверен MD5 всего файла offsets. Из него заново
        выполнен исходный `select_ids`: 1106 положительно размеченных страниц и
        498 894 фоновых статьи с минимальными SHA-256 от `42:doc_id`.

        Контроль — 4096 равновероятных блоков по 6 соседних статей, без возвращения,
        seed 20261214. Число исходных статей делится на 6, поэтому вероятность включения
        одинакова для каждой статьи. Соседние статьи могут зависеть друг от друга:
        bootstrap перевыбирает целые блоки. Это учтено и для CDF, и для тематических долей.

        Статьи прочитаны прямо из официального архива через пакетные HTTP Range-запросы.
        Для каждого диапазона проверены границы, gzip CRC и все ожидаемые ID.
        В пересечении контроля с 500k дополнительно проверены SHA-256 полей title/url/text.
    '''), code('''
        compressed = source["compressed_record_bytes"]
        table(["Состав", "500k: n", "Исходный: n", "KS / max разница CDF, п.п.", "Медиана байтов: 500k / исходный", "Внутри допуска 1 п.п."],
              [[name, d["sample_n"], d["population_n"], f"{100*d['ks_distance']:.4f}",
                f"{d['sample_quantiles']['0.5']:.0f} / {d['population_quantiles']['0.5']:.0f}",
                d["ks_distance"] < result["practical_tolerances"]["compressed_record_cdf"]]
               for name,d in compressed.items()])
        fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for ax,(name,d) in zip(axes,compressed.items()):
            for key,label in (("sample_cdf","500k"),("population_cdf","Исходные 6.4M")):
                xy = np.array(d[key])
                ax.plot(xy[:,0],xy[:,1],label=label)
            ax.set(xscale="log",xlabel="Размер gzip-записи, байты",ylabel="CDF",
                   title="Все документы" if name=="whole" else "Фон без размеченных страниц")
            ax.legend(frameon=False)
            ax.grid(alpha=.2)
        figure(fig,"full_corpus_compressed_cdf")
    '''), md('''
        Размер сжатой записи измерен **для всей исходной популяции**. Это точная
        характеристика объёма хранимой статьи; она не подменяет число символов текста.
        Настоящие длины, структуру и лексические признаки проверяем ниже по независимым
        исходным текстам. В самом 500k соответствующие признаки вычислены для всех статей.
    '''), code('''
        structure = result["structure"]
        table(["Признак", "Эмпирический KS, п.п.", "Расстояние CDF на сетке, п.п.", "Верхняя граница с полосой, п.п.", "Допуск 3 п.п. выполнен", "Медиана: 500k / контроль"],
              [[name,f"{100*d['empirical_ks']:.3f}",f"{100*d['grid_cdf_distance']:.3f}",
                f"{100*d['upper_cdf_distance']:.3f}",d["equivalent_within_3pp_on_grid"],
                f"{d['full_quantiles']['0.5']:.0f} / {d['original_quantiles']['0.5']:.0f}"]
               for name,d in structure.items()])
        fig,axes = plt.subplots(1,3,figsize=(13,3.7),layout="constrained")
        for ax,(name,d) in zip(axes,structure.items()):
            xy = np.array(d["cdf"])
            ax.plot(xy[:,0],xy[:,1],label="500k")
            ax.plot(xy[:,0],xy[:,2],label="Независимый контроль")
            ax.set(xlabel=name,ylabel="CDF")
            ax.set_xscale("symlog",linthresh=1)
            ax.grid(alpha=.2)
            ax.legend(frameon=False)
        figure(fig,"full_corpus_text_cdf")
    '''), md('''
        Для структуры построены одновременные bootstrap-полосы на сетке до 201
        квантильной точки 500k, с коррекцией по трём признакам. Верхняя граница равна
        наблюдаемому расстоянию на этой сетке плюс ширина полосы. Утверждение с полосой
        относится к этой сетке; отдельный эмпирический KS рассчитан по всем значениям.

        Для тематических прокси ниже — одновременные 95% интервалы с Bonferroni-коррекцией
        по 14 оценкам: семь индикаторов для всего среза и семь для фона. Всего 5000
        кластерных перевыборок. Это две явно указанные семьи проверок: структура и тематика.
    '''), code('''
        topics = result["thematic_proxies"]
        table(["Прокси", "Доля в 500k", "Оценка в исходном", "Δ, п.п.", "Одновременный 95% интервал Δ, п.п.", "Внутри ±2 п.п.", "Фон: внутри ±2 п.п."],
              [[r["group"],f"{r['full_share']:.2%}",f"{r['original_estimate']:.2%}",
                f"{100*r['difference']:+.3f}",
                str([round(100*x,3) for x in r["simultaneous_ci95"]]),
                r["equivalent_within_2pp"],r["background_equivalent_within_2pp"]] for r in topics])
        fig,ax = plt.subplots(figsize=(8,4.2),layout="constrained")
        delta = np.array([100*r["difference"] for r in topics])
        bounds = np.array([[100*x for x in r["simultaneous_ci95"]] for r in topics])
        ax.axvspan(-2,2,color="#147d92",alpha=.08,label="Практический допуск ±2 п.п.")
        ax.errorbar(delta,np.arange(len(topics)),
                    xerr=np.maximum(np.vstack([delta-bounds[:,0],bounds[:,1]-delta]),0),fmt="o",color="#147d92",capsize=3)
        ax.set_yticks(np.arange(len(topics)),[r["group"] for r in topics])
        ax.axvline(0,color="gray",linewidth=.8)
        ax.set_xlabel("Доля в 500k минус доля в исходном корпусе, п.п.")
        ax.legend(frameon=False)
        figure(fig,"full_corpus_topic_intervals")
    '''), code('''
        checks = {
            "Отбор всех 500k ID воспроизведён": source["exact_selection_match"],
            "Размеры записей: CDF в пределах 1 п.п.": all(d["ks_distance"] < .01 for d in compressed.values()),
            "Структура текста на сетке: верхние границы <3 п.п.": all(d["equivalent_within_3pp_on_grid"] for d in structure.values()),
            "Семь тематических долей всего среза: интервалы внутри ±2 п.п.": all(r["equivalent_within_2pp"] for r in topics),
            "Семь тематических долей фона: интервалы внутри ±2 п.п.": all(r["background_equivalent_within_2pp"] for r in topics),
        }
        table(["Критерий", "Подтверждён"],list(checks.items()))
        if all(checks.values()):
            display(Markdown("**Итог: репрезентативность 500k относительно исходного корпуса "
                             "подтверждена по проверенным характеристикам в заявленных допусках.**"))
        else:
            display(Markdown("**Некоторые критерии не подтверждены; результаты выше показывают, какие именно.**"))
    '''), md('''
        Семь индикаторов проверяют наличие фиксированных целых слов в первых 2000
        символах: это пересекающиеся лексические прокси, а не истинные доменные метки.
        Их словари доступны в `analysis_tools.LEXICAL_GROUPS` и сохранённом JSON.
        Проверки не покрывают каждую возможную редкую тему, язык или свойство статьи.

        Принудительное включение 1106 ответов раскрыто: доля размеченных страниц
        отличается от исходного корпуса. Это известная малая по абсолютной доле страта,
        а не равномерный отбор всех документов. Влияние на общие измеренные признаки
        проверено и для всего среза, и для фона отдельно.

        **Сходство документов не означает одинаковой сложности ранжирования:** в 500k
        меньше конкурентов, чем в 6.4M. Метрики поиска на 500k относятся к уменьшенному
        корпусу. Пилот против 500k и более сильное смещение пилота разобраны в ноутбуке 07.
    ''')]


def main():
    for name, cells in (("06_max_df_analysis.ipynb", max_df_notebook()),
                         ("07_corpus_representativeness.ipynb", corpus_notebook()),
                         ("08_full_corpus_validation.ipynb", full_corpus_notebook())):
        notebook = nbf.v4.new_notebook(cells=cells,
            metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                      "language_info":{"name":"python","version":"3.11"}})
        nbf.validate(notebook)
        nbf.write(notebook, ROOT/name)
        print(name)


if __name__ == "__main__":
    main()
