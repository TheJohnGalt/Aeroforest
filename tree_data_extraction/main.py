import laspy
import matplotlib
import numpy as np
from pathlib import Path

def find_centers(x_points, y_points):
    # Центр горизонтального среза точек: используем как примерную ось дерева.
    return np.mean(x_points), np.mean(y_points)


def diameter_at_height_m(las, min_height=1.0, max_height=1.3):
    # Работаем с высотой относительно нижней точки, чтобы срезы начинались от основания дерева.
    z_relative = np.asarray(las.z) - np.min(las.z)
    height_mask = (z_relative >= min_height) & (z_relative <= max_height)

    if not np.any(height_mask):
        return None

    x_points = np.asarray(las.x)[height_mask]
    y_points = np.asarray(las.y)[height_mask]
    center_x, center_y = find_centers(x_points, y_points)
    distances = np.sqrt((x_points - center_x) ** 2 + (y_points - center_y) ** 2)

    # Среднее расстояние от центра считаем радиусом; диаметр равен радиусу * 2.
    return np.mean(distances) * 2


def diameters_by_slices_m(las, slice_thickness=0.1):
    # Делим дерево на горизонтальные срезы и считаем диаметр для каждого среза.
    tree_height = np.max(las.z) - np.min(las.z)
    diameters = []
    current_height = 0.0

    while current_height < tree_height:
        next_height = min(current_height + slice_thickness, tree_height)
        diameter_m = diameter_at_height_m(las, current_height, next_height)
        if diameter_m is not None:
            diameters.append(diameter_m)
        current_height = next_height

    return np.asarray(diameters)

def main_trunk_diameter(dims):
    # Диаметр ствола оцениваем по самому частому интервалу диаметров.
    hist, bin_edges = np.histogram(dims, bins=8)
    hist_array = np.column_stack([
        bin_edges[:-1],
        bin_edges[1:],
        hist
    ])

    highest_interval = hist_array[np.argmax(hist)]
    vals_in_HI = dims[(dims > highest_interval[0]) & (dims < highest_interval[1])]

    return vals_in_HI.mean()

def main_crown_diameter(dims):
    # Диаметр кроны приближенно считаем как самый большой диаметр среза.
    return dims.max()

def full_height(las):
    # Координаты LAS у нас в метрах, поэтому max Z - min Z дает полную высоту дерева.
    return las.z.max() - las.z.min()

def batch_tree_analysis(folder_path):
    # Колонки результата: номер дерева, диаметр ствола, диаметр кроны, полная высота.
    rows = []

    for tree_number, las_path in enumerate(sorted(Path(folder_path).glob("*.las")), start=1):
        las = laspy.read(las_path)
        diameters = diameters_by_slices_m(las)

        # Пустой набор диаметров возможен, если в файле нет точек для оценки диаметра.
        if len(diameters) == 0:
            trunk_diameter = np.nan
            crown_diameter = np.nan
        else:
            trunk_diameter = main_trunk_diameter(diameters)
            crown_diameter = main_crown_diameter(diameters)

        rows.append([
            tree_number,
            trunk_diameter,
            crown_diameter,
            full_height(las),
        ])

    return np.asarray(rows)


if __name__ == "__main__":
    # Пример пакетной обработки отдельных файлов деревьев из TreeLearn.
    batch = batch_tree_analysis("../outputs/treelearn/gs100i_2026-07-08-14-58-04_filter_map/results/individual_trees/completely_inside")
    np.savetxt("data.csv", batch, delimiter=",", fmt=["%d", "%.3f", "%.3f", "%.3f"])
