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

def load_or_create_noise(noise_path: str, shape: tuple) -> np.ndarray:
    if os.path.exists(noise_path):
        logger.info(f"[INFO] Loading fixed noise from: {noise_path}")
        noise = np.load(noise_path)
        if noise.shape != shape:
            raise ValueError(f"[X] Existing noise shape {noise.shape} doesn't match required shape {shape}")
    else:
        logger.info(f"[INFO] Creating new uniform noise with mean=0, std=1, shape={shape}")
        low = -np.sqrt(3)
        high = np.sqrt(3)
        noise = np.random.uniform(low=low, high=high, size=shape)
        np.save(noise_path, noise)
        logger.info(f"[OK] Fixed uniform noise saved to: {noise_path}")
    return noise


def eval_fixed_noise_baseline(dir_path: str = '', max_true_images=1000, save_path: str = './', noise_path: str = './noise_reference.npy'):
    if save_path.endswith('.csv'):
        raise ValueError(f"[X] save_path 应该是目录路径，而不是文件名：{save_path}")

    logger.info('--- Evaluation started: Fixed Noise vs CNN Ground Truth ---')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"metrics_fixed_noise_{timestamp}.csv"
    csv_path = os.path.join(save_path, filename)

    print(f"[INFO] Saving metrics CSV to: {csv_path}")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # === 加载 CNN 训练数据 ===
    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    # === 提取 Ground Truth 图像 ===
    _, true_img_data = ws.extract_samples(dataset_part='test', idx_samples='all')
    true_img_data = true_img_data[:max_true_images].reshape((max_true_images, -1))
    target_dim = true_img_data.shape[1]

    # === 获取范围，生成/加载固定噪声 ===
    val_min, val_max = true_img_data.min(), true_img_data.max()
    noise_img_data = load_or_create_noise(noise_path, shape=(max_true_images, target_dim))

    # === 构建评估数据结构 ===
    fwd_model = {
        'elems': ws.getattr_dataset('fwd_model')['elems'],
        'nodes': ws.getattr_dataset('fwd_model')['nodes']
    }
    true_img_data = standard_scaler(true_img_data)
    img_data = [
        ImageDataset(true_img_data, 'CNN Ground Truth Image', fwd_model, {}),
        ImageDataset(noise_img_data, 'Fixed Random Uniform Noise', fwd_model, {})
    ]

    img_data = trunc_img_data_nb_samples(img_data, max_nb=1000)
    results = compute_eval(img_data)

    # === 显示指标图 ===
    plot_eval_results(results, axis='linear')

    # === 保存 CSV ===
    output_dir = "C:/Chen/metrics_result/Noise"
    
    
    os.makedirs(output_dir, exist_ok=True)
    
    for res in results:
        res.save(file_path=output_dir, export_csv=True)
    #output CSV


    return results


if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    main_log()
    change_level_logging(logging.INFO)

    save_path = 'C:/Chen/EIT/eit_ai/Metrics'
    noise_path = 'C:/Chen/EIT/eit_ai/noise_reference.npy'
    eval_fixed_noise_baseline(dir_path='', max_true_images=1000, save_path=save_path, noise_path=noise_path)
    plt.show()
