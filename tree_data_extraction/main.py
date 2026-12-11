import laspy
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from skimage.measure import ransac, CircleModel
from sklearn.cluster import DBSCAN
from scipy.ndimage import label
from sklearn.decomposition import PCA
import copy
import math

RANSAC_MEAN_THRESHOLD = 0.5
RANSAC_MIN_SAMPLES = 5
RANSAC_MIN_CHORD_THRESHOLD = 0.3 # порог, задаёт минимальное соотношение длинны хорды дуги окружности, на которой лежат точки выделенные RANSAC, и диаметра окружности
TREE_SLICE_DENSITY_THRESHOLD = 10
TREE_GROUP_HEIGHT_WIDTH_RATIO_THRESHOLD = 1.2 # порог соотношения высоты к ширине облака точек, при котором облако отфильтровывается
TREE_GROUP_HISTOGRAM_BIN_SIZE = 0.5
TREE_GROUP_HISTOGRAM_THRESHOLD = 0.05 # порог при котором бин считаеться полным

rng = np.random.default_rng()

RANSAC_previous_inlier_points = None

RANSAC_based_centers = []
RANSAC_based_dims = []

mean_based_dims = []
mean_based_centers = []

def find_closest_n_points(points_initial, n_points):
    closest_point_index = []
    for n in n_points:
        closest_point_index.append(np.argmin(np.sum((points_initial - n) ** 2, axis=1)))

    return closest_point_index

def find_centers(x_points, y_points):
    # Центр горизонтального среза точек: используем как примерную ось дерева.
    return np.mean(x_points), np.mean(y_points)

def filter_point_cloud(las):
    # фильтрует выбросы через DBSCAN кластеризацию
    points = np.vstack((las.x, las.y, las.z)).transpose()
    dbscan = DBSCAN(eps=0.5, min_samples=15, algorithm="kd_tree", n_jobs=-1)
    
    labels = dbscan.fit_predict(points)

    filtered_points = points[labels != -1]

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])  # Точность до миллиметра

    new_las = laspy.LasData(header)
    new_las.x = filtered_points[:, 0]
    new_las.y = filtered_points[:, 1]
    new_las.z = filtered_points[:, 2]

    return las

def filter_grouped_trees(las):
    # фильтрует ошибку сегментации, при которой несколько деревьев на краю облака точек могут быть сгруппированы в одно облако
    BB_size = las.header.maxs - las.header.mins
    BB_height_ratio = BB_size[2] / math.sqrt(BB_size[0]**2 + BB_size[1]**2)

    n_features = vertical_density_histogram(las)

    return True if BB_height_ratio > TREE_GROUP_HEIGHT_WIDTH_RATIO_THRESHOLD and n_features == 1 else False

def vertical_density_histogram(las):
    
    x = np.array(las.x)
    y = np.array(las.y)

    width =  np.max(x) - np.min(x)
    height = np.max(y) - np.min(y)
    nx = int(np.ceil(width / TREE_GROUP_HISTOGRAM_BIN_SIZE))
    ny = int(np.ceil(height / TREE_GROUP_HISTOGRAM_BIN_SIZE))
    
    x_edges = np.min(x) + np.arange(nx + 1) * TREE_GROUP_HISTOGRAM_BIN_SIZE
    y_edges = np.min(y) + np.arange(ny + 1) * TREE_GROUP_HISTOGRAM_BIN_SIZE

    density_grid, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])

    ptp = np.ptp(density_grid)

    norm_grid = (density_grid - density_grid.min()) / ptp

    norm_grid = np.where(norm_grid > 0.3, 1.0, 0.0)

    grid_map, num_features = label(norm_grid, structure=np.ones((3, 3), dtype=int))

    return num_features

def filter_outliers(dists):
    q25 = np.percentile(dists, 25)
    q75 = np.percentile(dists, 75)

    iqr = q75 - q25

    lower_bound = q25 - 1.5 * iqr
    upper_bound = q75 + 1.5 * iqr

    filtered_dists = dists[(dists >= lower_bound) & (dists <= upper_bound)]

    return filtered_dists

def fit_circle_RANSAC(las):
    """Подбирает окружность по XY-точкам LAS-среза и возвращает [center_x, center_y, radius]."""
    points = np.column_stack((np.asarray(las.x), np.asarray(las.y)))
    points = points[np.isfinite(points).all(axis=1)]

    global RANSAC_previous_inlier_points

    if len(points) < 3:
        raise ValueError("At least three finite points are required to fit a circle.")
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Cannot fit a circle to collinear or identical points.")

    initial_inliers = None

    if RANSAC_previous_inlier_points is not None:
        ri_index = rng.choice(len(RANSAC_previous_inlier_points), size=RANSAC_MIN_SAMPLES, replace=False)
        random_inliers = RANSAC_previous_inlier_points[ri_index]
        ii_index = find_closest_n_points(points_initial=points, n_points=random_inliers)

        initial_inliers = np.isin(np.arange(len(points)), ii_index)

    # Точки с отклонением от окружности менее 2 см считаем согласованными с моделью.
    model, inliers = ransac(
        points,
        CircleModel,
        min_samples=RANSAC_MIN_SAMPLES,
        residual_threshold=0.02,
        max_trials=100,
        stop_probability=0.99,
        rng=0,
        initial_inliers=initial_inliers
    )
    if not model:
        raise ValueError("RANSAC could not fit a circle to the slice.")

    center_x, center_y = model.center
    radius = model.radius
    if not np.isfinite([center_x, center_y, radius]).all() or radius <= 0:
        raise ValueError("RANSAC returned invalid circle parameters.")

    inliers_center = np.mean(points[inliers], axis=0)
    distances = np.linalg.norm(inliers_center - points[inliers], axis=1)
    
    chord_radius_ratio = max(distances) / model.radius

    RANSAC_previous_inlier_points = points[inliers]
    return float(center_x), float(center_y), float(radius), float(inliers.mean()), float(chord_radius_ratio)

def diameter_at_height_m(las, min_height=1.0, max_height=1.3):
    # Работаем с высотой относительно нижней точки, чтобы срезы начинались от основания дерева.
    z_relative = np.asarray(las.z) - np.min(las.z)
    height_mask = (z_relative >= min_height) & (z_relative <= max_height)

    if not np.any(height_mask):
        return None

    x_points = np.asarray(las.x)[height_mask]
    y_points = np.asarray(las.y)[height_mask]
    mean_center_x, mean_center_y = find_centers(x_points, y_points)
    distances = np.sqrt((x_points - mean_center_x) ** 2 + (y_points - mean_center_y) ** 2)

    f_dist = filter_outliers(distances)
    if len(f_dist) == 0:
        return None
    max_filtered_radius = np.max(f_dist)

    try:
        center_x, center_y, radius, inlier_ratio, chord_radius_ratio = fit_circle_RANSAC(las[height_mask])
        density = np.count_nonzero(height_mask) / (3.14 * max_filtered_radius**2)

        if inlier_ratio >= RANSAC_MEAN_THRESHOLD and density >= TREE_SLICE_DENSITY_THRESHOLD and chord_radius_ratio > RANSAC_MIN_CHORD_THRESHOLD:
            RANSAC_based_centers.append([center_x, center_y])
            RANSAC_based_dims.append(radius * 2)
            return radius * 2, center_x, center_y
        else:
            raise ValueError("inlier ratio smaller than threshold")
    except ValueError:

        # Расстояние от центра считаем радиусом; диаметр равен радиусу * 2.
        mean_based_centers.append([mean_center_x, mean_center_y])
        mean_based_dims.append(max_filtered_radius * 2)
        return max_filtered_radius * 2, mean_center_x, mean_center_y

def diameters_by_slices_m(las, slice_thickness=0.3):
    # Делим дерево на горизонтальные срезы и считаем диаметр для каждого среза.
    tree_height = np.max(las.z) - np.min(las.z)
    diameters = []
    current_height = 0.0

    while current_height < tree_height:
        next_height = min(current_height + slice_thickness, tree_height)
        
        res = diameter_at_height_m(las, current_height, next_height)
        if res is not None:
            diameter_m, _, _ = res
            diameters.append(diameter_m)
        current_height = next_height

    return np.asarray(diameters)

def main_trunk_diameter(dims):
    return np.mean(dims) if len(dims) else None

def main_crown_diameter(dims):
    return np.max(dims) if len(dims) else None

def full_height(las):
    # Координаты LAS у нас в метрах, поэтому max Z - min Z дает полную высоту дерева.
    return las.z.max() - las.z.min()

def batch_tree_analysis(folder_path):
    # Колонки результата: имя файла, диаметр ствола, диаметр кроны, полная высота, положение по оси X, положение по оси Y.
    rows = []

    for tree_number, las_path in enumerate(sorted(Path(folder_path).glob("*.las")), start=1):

        global RANSAC_previous_inlier_points

        las = laspy.read(las_path)

        las = filter_point_cloud(las)
        RANSAC_based_centers.clear()
        RANSAC_based_dims.clear()
        mean_based_centers.clear()
        mean_based_dims.clear()
        RANSAC_previous_inlier_points = None

        if filter_grouped_trees(las):

            diameters_by_slices_m(las)

            # Оцениваем группы независимо: отсутствие одной не отменяет результат другой.
            trunk_diameter = main_trunk_diameter(RANSAC_based_dims)
            if trunk_diameter is None:
                trunk_diameter = main_trunk_diameter(mean_based_dims)

            crown_diameter = main_crown_diameter(mean_based_dims)

            if len(RANSAC_based_centers) >= 3:
                centers = RANSAC_based_centers
            else:
                centers = mean_based_centers

            if centers:
                trunk_x, trunk_y = np.mean(centers, axis=0)
            else:
                trunk_x, trunk_y = np.nan, np.nan

            rows.append([
                las_path.name,
                trunk_diameter,
                crown_diameter,
                full_height(las),
                trunk_x,
                trunk_y,
            ])

            print(f"tree number {tree_number} of file {las_path.name} done")

        else:
            print(f"возможная ошибка сегментации, файл {las_path.name}")

    return np.asarray(rows, dtype=object)

def plot_slices_points(tree_file_path, slice_thickness=0.3):

    global RANSAC_previous_inlier_points

    if not np.isfinite(slice_thickness) or slice_thickness <= 0:
        raise ValueError("slice_thickness must be finite and greater than zero.")

    las = laspy.read(tree_file_path)
    las = filter_point_cloud(las)
    RANSAC_based_centers.clear()
    RANSAC_based_dims.clear()
    mean_based_centers.clear()
    mean_based_dims.clear()
    RANSAC_previous_inlier_points = None
    z_relative = np.asarray(las.z) - np.min(las.z)
    x = np.asarray(las.x)
    y = np.asarray(las.y)
    tree_height = np.max(z_relative)
    slice_bounds = []
    current_height = 0.0
    while current_height < tree_height:
        next_height = min(current_height + slice_thickness, tree_height)
        slice_bounds.append((current_height, next_height))
        current_height = next_height
    slices_count = max(1, len(slice_bounds))

    cols = int(np.ceil(np.sqrt(slices_count)))
    rows = int(np.ceil(slices_count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4), squeeze=False)
    axes = axes.ravel()

    for slice_index, (min_height, max_height) in enumerate(slice_bounds):
        height_mask = (z_relative >= min_height) & (z_relative <= max_height)
        ax = axes[slice_index]

        if np.any(height_mask):
            x_points = x[height_mask]
            y_points = y[height_mask]
            diameter_result = diameter_at_height_m(las, min_height, max_height)
            ax.scatter(x_points, y_points, s=2)
            if diameter_result is not None:
                diameter_m, center_x, center_y = diameter_result
                ax.add_patch(plt.Circle((center_x, center_y), diameter_m / 2, fill=False, edgecolor="red", linewidth=1.5))
                ax.scatter(center_x, center_y, c="red", s=20)
                ax.autoscale_view()

        ax.set_box_aspect(1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("")
        ax.tick_params(labelbottom=False, labelleft=False)

    for ax in axes[len(slice_bounds):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    return fig

def plot_vertical_density(tree_file_path, pixel_size=0.25):
    # 1. Чтение облака точек (X и Y достаточно для проекции сверху)
    las = laspy.read(tree_file_path)
    las = filter_point_cloud(las)
    x = np.array(las.x)
    y = np.array(las.y)

    if len(x) == 0:
        print("Облако точек пустое.")
        return

    # 2. Вычисление границ (Bounding Box)
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)

    width = x_max - x_min
    height = y_max - y_min

    # 3. Расчет количества пикселей (бинов) с округлением в большую сторону
    # Защита от нулевой ширины/высоты (если в облаке всего 1 точка)
    nx = max(1, int(np.ceil(width / pixel_size)))
    ny = max(1, int(np.ceil(height / pixel_size)))

    # 4. Формирование границ столбцов с точным шагом
    x_edges = x_min + np.arange(nx + 1) * pixel_size
    y_edges = y_min + np.arange(ny + 1) * pixel_size

    # Подсчет количества точек в каждом вертикальном столбце (форма матрицы: nx, ny)
    density_grid, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])

    ptp = np.ptp(density_grid)

    density_grid = (density_grid - density_grid.min()) / ptp

    density_grid = np.where(density_grid > 0.3, 1.0, 0.0)

    # Транспонируем матрицу (.T), так как в imshow первая ось — это строки (Y), а вторая — столбцы (X)
    density_grid = density_grid.T

    fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.imshow(
        density_grid,
        origin="lower",
        cmap="Greys",  # Можно заменить на 'hot', 'inferno', 'plasma' или 'Greys'
        aspect="equal",
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
    )

    # Добавляем шкалу интенсивности
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Количество точек в столбце (0.1 × 0.1 м)")

    ax.set_title(f"Карта вертикальной плотности (сетка {nx} × {ny} пикселей)")
    ax.set_xlabel("X (м)")
    ax.set_ylabel("Y (м)")

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    # Пример пакетной обработки отдельных файлов деревьев из TreeLearn.
    batch = batch_tree_analysis("../outputs/treelearn/gs100i_2026-07-16-15-27-47_filter_map/results/individual_trees/completely_inside")
    np.savetxt("../outputs/tree_data_extraction_output/test_res_2.csv", batch, delimiter=",", fmt=["%s", "%.2f", "%.2f", "%.2f", "%.2f", "%.2f"], header="file_name,trunk_diameter,crown_diameter,height,x,y", comments="", encoding="utf-8")

    #las = laspy.read("../outputs/treelearn/gs100i_2026-07-16-15-27-47_filter_map/results/individual_trees/completely_inside/100.las")

    #plot_slices_points("../outputs/treelearn/gs100i_2026-07-16-15-27-47_filter_map/results/individual_trees/completely_inside/179.las")

    #plot_vertical_density("../outputs/treelearn/gs100i_2026-07-16-15-27-47_filter_map/results/individual_trees/completely_inside/179.las", pixel_size=TREE_GROUP_HISTOGRAM_BIN_SIZE)

    #vertical_density_histogram(laspy.read("../outputs/treelearn/gs100i_2026-07-16-15-27-47_filter_map/results/individual_trees/completely_inside/129.las"))
