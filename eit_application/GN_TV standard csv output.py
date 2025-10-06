import os
import datetime
import logging
import numpy as np

from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.raw_data.load_eidors import load_eidors_solution
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace
from eit_ai.eval_utils import ImageDataset, compute_eval, trunc_img_data_nb_samples

logger = logging.getLogger(__name__)

BASE_OUTPUT_DIR = r'C:\Chen\EIT\eit_ai\GN_metrics'
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(BASE_OUTPUT_DIR, current_time)
os.makedirs(output_dir, exist_ok=True)

def standard_scaler(data: np.ndarray) -> np.ndarray:
    """
    每个样本做标准化：均值归0，标准差归1
    """
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True) + 1e-8
    return (data - mean) / std

def to_2d_float(arr: np.ndarray) -> np.ndarray:
    """确保输入为 (N, n_elems) 的二维 float64。"""
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float64, copy=False)

def eval_pipeline(dir_path: str = '', num_images: int = 5):
    logger.info('### Start GN-only evaluation (No additional normalization) ###')

    # 加载数据
    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    fwd_model = ws.getattr_dataset('fwd_model')

    # GN 数据（元素域）
    eidors_img_data = load_eidors_solution(
        metadata=metadata,
        initialdir=os.path.split(metadata.raw_src_file[0])[0]
    )
    gn_img_data = eidors_img_data[0][0]

    # True 数据（元素域）
    _, true_img_data = ws.extract_samples(dataset_part='test', idx_samples='all')

    num = min(num_images, gn_img_data.shape[0], true_img_data.shape[0])
    gn_img_data = gn_img_data[:num]
    true_img_data = true_img_data[:num]

    # 转成二维浮点数组
    true_2d = to_2d_float(true_img_data)
    gn_2d   = to_2d_float(gn_img_data)

    true_2d = standard_scaler(true_2d)

    # 一致性检查
    assert true_2d.shape == gn_2d.shape, f"Shape mismatch: {true_2d.shape} vs {gn_2d.shape}"
    assert not np.isnan(true_2d).any(), "true_img_data has NaN"
    assert not np.isnan(gn_2d).any(),   "gn_img_data has NaN"

    # 构造数据集并计算指标
    img_data = [
        ImageDataset(true_2d, 'True Image', fwd_model),
        ImageDataset(gn_2d,   'GN (TV) Reconstructed', fwd_model),
    ]
    img_data = trunc_img_data_nb_samples(img_data, max_nb=num)

    results = compute_eval(img_data)

    # 保存 CSV
    for res in results:
        res.save(file_path=output_dir, export_csv=True)

    logger.info(f"Metrics saved to {output_dir}")
    print(f"Evaluation completed. Metrics saved to: {output_dir}")

if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    main_log()
    change_level_logging(logging.DEBUG)

    dir_path = ''
    eval_pipeline(dir_path, num_images=1000)