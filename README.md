# SLAM TreeLearn tools

Небольшой проект для запуска TreeLearn-инференса по `.las/.laz` облакам точек и последующего анализа отдельных деревьев.

## Структура

- `run_treelearn_inference.py` - готовит входной файл, конфиг TreeLearn и запускает pipeline.
- `tree_data_extraction/main.py` - считает диаметр ствола, диаметр кроны и высоту по отдельным `.las` файлам деревьев.
- `input_files/` - место для исходных `.las/.laz` файлов. В git хранится только пустая папка.
- `outputs/` - место для результатов TreeLearn. В git хранится только пустая папка.
- `TreeLearn/` - внешний репозиторий TreeLearn, не хранится в этом git-репозитории.
- `.venv/` - локальное Python-окружение, не хранится в git.

## Установка

Создать окружение:

```cmd
python -m venv .venv
```

Активировать окружение в CMD:

```cmd
.venv\Scripts\activate
```

Установить зависимости из сохраненного списка:

```cmd
python -m pip install -r requirements.txt
```

Если папки `TreeLearn` еще нет, склонировать внешний репозиторий:

```cmd
git clone https://github.com/ecker-lab/TreeLearn.git TreeLearn
```

Установить TreeLearn в текущее окружение как editable-пакет:

```cmd
python -m pip install -e TreeLearn
```

## Запуск TreeLearn

Положить входной `.las` или `.laz` файл в `input_files/`, затем запустить (также можно вручную изменить поле DEFAULT_INPUT в run_treelearn_inference.py):

```cmd
python run_treelearn_inference.py --input input_files\your_cloud.laz
```

Результаты появятся в `outputs\treelearn\<имя_входного_файла>\results`.

Полезные параметры:

```cmd
python run_treelearn_inference.py --input input_files\your_cloud.laz --reuse-tiles
```

```cmd
python run_treelearn_inference.py --input input_files\your_cloud.laz --save-pointwise
```

## Запуск анализатора деревьев

Анализатор ожидает папку с отдельными `.las` файлами деревьев, например из результата TreeLearn:

```cmd
python tree_data_extraction\main.py
```

По текущему примеру скрипт берет деревья из `outputs\treelearn\gs100i_2026-07-08-14-58-04_filter_map\results\individual_trees\completely_inside` и сохраняет таблицу в `tree_data_extraction\data.csv`.

Формат строк результата:

```text
номер_дерева, диаметр_ствола_м, диаметр_кроны_м, высота_м
```
