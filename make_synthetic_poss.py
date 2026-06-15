"""
Генератор синтетического датасета в формате SemanticKITTI / SemanticPOSS.

Зачем: официальный SemanticPOSS (pku.edu.cn) недоступен, а ноутбук Task4_2
ожидает датасет в папке ``poss`` в формате SemanticKITTI. Этот скрипт создаёт
маленький, но структурно корректный датасет, чтобы все ячейки ноутбука
(загрузка → инференс → обучение → тест) отработали end-to-end на CPU.

Формат (как читает open3d-ml SemanticKITTI):
  poss/dataset/sequences/<seq>/velodyne/<NNNNNN>.bin   float32, shape (-1, 4): x,y,z,intensity
  poss/dataset/sequences/<seq>/labels/<NNNNNN>.label   uint32: младшие 16 бит = raw semantic id,
                                                        старшие 16 бит = instance id

Сырые semantic id берутся из learning_map SemanticKITTI, чтобы remap дал классы 0..19.
Метки расставляются по блокам пространства → пространственно-связные => RandLA-Net
способна частично подогнаться (loss снижается), хотя данные искусственные.
"""
import os
import numpy as np

# Детерминированный генератор — воспроизводимость.
RNG = np.random.default_rng(2024)

# Папка с датасетом рядом со скриптом / ноутбуком.
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poss")
SEQ_ROOT = os.path.join(ROOT, "dataset", "sequences")

# Сколько сканов в каждой последовательности (00..05).
# 00-03 — обучение, 04 — тест, 05 — валидация (как в ноутбуке).
SCANS_PER_SEQ = {"00": 3, "01": 3, "02": 3, "03": 3, "04": 2, "05": 2}

POINTS_PER_SCAN = 60000          # > num_points(45056) RandLA-Net после grid_subsampling(0.06)
EXTENT_XY = 25.0                 # x,y ∈ [-25, 25] м
EXTENT_Z = 3.0                   # z ∈ [-3, 3] м  (объём ≫ 60k·0.06³ ⇒ voxel-коллизий почти нет)
BLOCK = 5.0                      # размер блока для пространственно-связных меток (м)

# Repräsentative сырые semantic id SemanticKITTI (learning_map → train id 1..19).
RAW_LABELS = np.array(
    [10, 11, 15, 18, 13, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81],
    dtype=np.uint32,
)


def make_scan():
    """Одно облако точек (N,4) float32 и метки (N,) uint32 с блочной структурой."""
    pts = np.empty((POINTS_PER_SCAN, 4), dtype=np.float32)
    pts[:, 0] = RNG.uniform(-EXTENT_XY, EXTENT_XY, POINTS_PER_SCAN)  # x
    pts[:, 1] = RNG.uniform(-EXTENT_XY, EXTENT_XY, POINTS_PER_SCAN)  # y
    pts[:, 2] = RNG.uniform(-EXTENT_Z, EXTENT_Z, POINTS_PER_SCAN)    # z
    pts[:, 3] = RNG.uniform(0.0, 1.0, POINTS_PER_SCAN).astype(np.float32)  # intensity

    # Метка = детерминированная функция блока пространства → соседи делят класс.
    bx = np.floor((pts[:, 0] + EXTENT_XY) / BLOCK).astype(np.int64)
    by = np.floor((pts[:, 1] + EXTENT_XY) / BLOCK).astype(np.int64)
    bz = np.floor((pts[:, 2] + EXTENT_Z) / BLOCK).astype(np.int64)
    block_hash = (bx * 73856093) ^ (by * 19349663) ^ (bz * 83492791)
    sem = RAW_LABELS[np.abs(block_hash) % len(RAW_LABELS)].astype(np.uint32)

    # instance id = 0 (старшие 16 бит) → label == sem.
    labels = sem.astype(np.uint32)
    return pts, labels


def main():
    n_scans = 0
    for seq, n in SCANS_PER_SEQ.items():
        vel_dir = os.path.join(SEQ_ROOT, seq, "velodyne")
        lab_dir = os.path.join(SEQ_ROOT, seq, "labels")
        os.makedirs(vel_dir, exist_ok=True)
        os.makedirs(lab_dir, exist_ok=True)
        for i in range(n):
            pts, labels = make_scan()
            name = f"{i:06d}"
            pts.tofile(os.path.join(vel_dir, name + ".bin"))
            labels.tofile(os.path.join(lab_dir, name + ".label"))
            n_scans += 1
        print(f"seq {seq}: {n} сканов ({POINTS_PER_SCAN} точек каждый)")
    print(f"Готово: {n_scans} сканов в {SEQ_ROOT}")


if __name__ == "__main__":
    main()
