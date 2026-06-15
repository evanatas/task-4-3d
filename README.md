# Занятие № 4 — Инструменты работы с 3D-данными (Task 4)

Учебное задание по 3D Computer Vision: обзор датасетов и библиотек для работы с
трёхмерными данными и практический пайплайн **семантической сегментации облаков
точек** моделью **RandLA-Net** средствами **Open3D-ML**.

## Состав

| Файл | Описание |
|------|----------|
| `2024_CV_Трёхмерные_модели_Занятие_4_Task4_1.ipynb` | **Теория** (64 markdown-ячейки): обзор датасетов 3D (KITTI/SemanticKITTI, ShapeNet, ModelNet, Pix3D, ABC, ScanNet, Semantic3D и др.) и библиотек (PyTorch Geometric, Kaolin, PyTorch3D, Open3D-ML, MMDetection3D…). |
| `2024_CV_Трёхмерные_модели_Занятие_4_Task4_2.ipynb` | **Практика**: загрузка датасета в формате SemanticKITTI/POSS → построение RandLA-Net → инференс → визуализация → обучение (10 эпох) → тест. Все ячейки **выполнены** с выводами. |
| `make_synthetic_poss.py` | Генератор синтетического датасета в формате SemanticKITTI/POSS (см. ниже). |
| `2024_CV_Трёхмерные_модели_Занятие_4_randlanet_semantickitti.yml` | Конфиг RandLA-Net для SemanticKITTI (из задания). |
| `2024_CV_…_randlanet_semantickitti_202201071330utc.pth` | Предобученный чекпоинт RandLA-Net/SemanticKITTI (из задания). |
| `randlanet_poss_trained_ckpt_00010.pth` | Чекпоинт, **полученный обучением** в этом запуске (10 эпох). |
| `randlanet_predictions.png` | Визуализация предсказаний (3D-скаттер + вид сверху BEV). |
| `test/sequences/04/predictions/*.label` | Предсказания на тестовой последовательности. |

## Среда выполнения

Ноутбук изначально рассчитан на **Linux + CUDA** и реальный датасет **SemanticPOSS**.
Здесь он выполнен на **Apple Silicon (macOS, CPU)**. Зависимости установлены в `.venv`:

```
torch==2.2.2  torchvision==0.17.2   # open3d 0.19 собран под PyTorch 2.2.x; на Mac работает CPU-ветка
numpy==1.26.4                        # open3d-ml требует numpy<2
open3d==0.19.0 (+ open3d-ml)
tensorboard
```

## Минимальные адаптации (логика задания сохранена)

1. **`device="cuda"` → `device="cpu"`** и **`num_workers=0`** в `SemanticSegmentation`.
   На этом Mac нет GPU; `num_workers=0` обходит ограничение multiprocessing-spawn
   в open3d-ml на macOS (иначе DataLoader не может запиклить локальный сэмплер).
2. **Синтетический датасет вместо SemanticPOSS.** Официальный источник
   `pku.edu.cn` недоступен, готового зеркала нет. `make_synthetic_poss.py` создаёт
   небольшой датасет в том же формате (`velodyne/*.bin` float32 `x,y,z,intensity`,
   `labels/*.label` uint32 с raw-id SemanticKITTI). Поэтому **метрики
   демонстрационные**, но весь конвейер выполняется по-настоящему.
3. **Визуализация без GUI.** Интерактивный `o3d.visualization.draw_geometries(...)`
   блокирует headless-запуск → заменён на статичный рендер matplotlib (3D + BEV)
   с сохранением `randlanet_predictions.png`.
4. **`logging.basicConfig(INFO)`** — иначе open3d-ml не печатает метрики
   (root-логгер по умолчанию на уровне WARNING).

## Воспроизведение

```bash
# из этой папки, окружение .venv c torch 2.2.2 / numpy<2 / open3d-ml
python make_synthetic_poss.py        # создаёт poss/dataset/sequences/00..05
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    2024_CV_Трёхмерные_модели_Занятие_4_Task4_2.ipynb
```

## Результаты обучения (синтетика, демонстрационные)

- Обучение: 10 эпох на CPU, loss train ≈ 2.4–2.6, train accuracy ≈ 0.18–0.26.
- Тест (последовательность 04): **Overall Accuracy ≈ 0.052, mIoU ≈ 0.0043**.

Низкие значения ожидаемы: метки в синтетическом датасете расставлены по блокам
пространства без реальной семантики, поэтому модели почти нечего обобщать. Цель
запуска — корректная отработка всего пайплайна Open3D-ML (data → inference →
train → test), а не достижение качества как на реальном SemanticPOSS.
