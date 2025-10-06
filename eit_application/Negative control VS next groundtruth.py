import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from eit_ai.eval_utils import ImageDataset, compute_eval, trunc_img_data_nb_samples
from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace
from eit_ai.draw_data import plot_eval_results
import logging

logger = logging.getLogger(__name__)
plt.rcParams['image.cmap'] = 'viridis'

def standard_scaler(data: np.ndarray):
    """
    StandardScaler 标准化：每行数据，均值归0，标准差归1
    """
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True) + 1e-8
    return (data - mean) / std

def build_misaligned_gt(true_img_data: np.ndarray, mode: str = "next", seed: int = 42) -> np.ndarray:
    """
    构造“错误配对”的 GT 基线：
    - mode="next": 第 i 行配对第 i+1 行，最后一行随机配一个非自身行
    - mode="random": 每一行随机配一个非自身行（可复现）
    返回：与 true_img_data 形状一致的 ndarray
    """
    n = true_img_data.shape[0]
    idx = np.arange(n)

    if mode == "next":
        mis_idx = (idx + 1) % n
        # 为了避免最后一个样本循环到第一个样本（如果你不想循环配对），
        # 我们把最后一个单独随机选一个非自身索引：
        rng = np.random.default_rng(seed)
        if n > 1:
            choices = np.delete(idx, n - 1)  # 不能选自己（最后一个）
            mis_idx[-1] = rng.choice(choices)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        mis_idx = np.empty_like(idx)
        for i in range(n):
            # 从非自身索引里随机抽一个
            choices = np.delete(idx, i)
            mis_idx[i] = rng.choice(choices)
    else:
        raise ValueError("mode must be 'next' or 'random'.")

    return true_img_data[mis_idx, :]

def eval_next_gt_baseline(
    dir_path: str = '',
    max_true_images: int = 1000,
    save_path: str = './',
    misalign_mode: str = 'next',  # 'next' 或 'random'
    seed: int = 42
):
    if save_path.endswith('.csv'):
        raise ValueError(f"[X] save_path 应该是目录路径，而不是文件名：{save_path}")

    logger.info('--- Evaluation started: Misaligned GT vs Original GT ---')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"metrics_misaligned_gt_{misalign_mode}_{timestamp}.csv"
    csv_path = os.path.join(save_path, filename)

    print(f"[INFO] Saving metrics CSV to: {csv_path}")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # === 加载 CNN 训练数据 ===
    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    # === 提取 Ground Truth 图像（test 集）===
    _, true_img_data = ws.extract_samples(dataset_part='test', idx_samples='all')

    # 安全裁剪：确保不超过真实数量
    n_avail = true_img_data.shape[0]
    n_use = min(max_true_images, n_avail)
    true_img_data = true_img_data[:n_use].reshape((n_use, -1))
    target_dim = true_img_data.shape[1]

    # === 构造“错位/随机”GT 作为基线 ===
    misaligned_gt = build_misaligned_gt(true_img_data, mode=misalign_mode, seed=seed)

    # === 获取前向模型（用于可视化/重建网格） ===
    fwd_model = {
        'elems': ws.getattr_dataset('fwd_model')['elems'],
        'nodes': ws.getattr_dataset('fwd_model')['nodes']
    }

    # === 标准化（与原脚本保持一致的逐行标准化）===
    true_img_data_std = standard_scaler(true_img_data)
    misaligned_gt_std = standard_scaler(misaligned_gt)

    # === 构建评估数据结构 ===
    img_data = [
        ImageDataset(true_img_data_std, 'Original GT Image', fwd_model, {}),
        ImageDataset(misaligned_gt_std, f"Misaligned GT ({misalign_mode})", fwd_model, {})
    ]

    # 限制样本数量（与原脚本一致）
    img_data = trunc_img_data_nb_samples(img_data, max_nb=1000)

    # === 计算评估指标并绘图 ===
    results = compute_eval(img_data)
    plot_eval_results(results, axis='linear')

    # === 保存 CSV（沿用你原先的输出路径逻辑）===
    output_dir = "C:/Chen/metrics_result/MisalignedGT"
    os.makedirs(output_dir, exist_ok=True)
    for res in results:
        res.save(file_path=output_dir, export_csv=True)

    return results

if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    main_log()
    change_level_logging(logging.INFO)

    save_path = 'C:/Chen/EIT/eit_ai/Metrics'
    # 使用“next”错位；如需完全随机基线，改成 misalign_mode='random'
    eval_next_gt_baseline(
        dir_path='',
        max_true_images=1000,
        save_path=save_path,
        misalign_mode='next',  # or 'random'
        seed=42
    )
    plt.show()
