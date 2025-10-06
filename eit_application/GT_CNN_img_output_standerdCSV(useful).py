import os
import datetime
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from eit_ai.draw_data import get_elem_nodal_data
from eit_ai.eval_utils import ImageDataset
from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace
from eit_ai.eval_utils import ImageDataset, compute_eval, trunc_img_data_nb_samples
from eit_model.model import EITModel
from eit_model.data import EITFrameMeasuredChannelVoltage
from eit_model.reconstruction import EITReconstruction, EITReconstructionData
from eit_model.solver_pyeit import PyEitRecParams, SolverPyEIT
from eit_model.plot import EITImage2DPlot
from eit_model.imaging import build_EITImaging

plt.rcParams['image.cmap'] = 'viridis'
logger = logging.getLogger(__name__)

def standard_scaler(data: np.ndarray):
    """
    StandardScaler 标准化：每行数据，均值归0，标准差归1，允许自然超界
    """
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True) + 1e-8
    scaled = (data - mean) / std
    return scaled

def set_pyeit() -> EITReconstruction:
    params = PyEitRecParams(
        mesh_generation_mode_2D=True,
        normalize=False,
        background=10
    )
    rec = EITReconstruction()
    eit_mdl = EITModel()
    eit_mdl.load_defaultmatfile()
    eit_mdl.set_refinement(0.1)
    rec.eit_model = eit_mdl
    rec.init_solver(SolverPyEIT, params)
    rec.imaging = build_EITImaging(eit_imaging="Time difference imaging", transform="Real", show_abs=False)
    return rec

def rec_image(rec: EITReconstruction, X_data: np.ndarray, nb: int = 1000):
    rec.enable_rec()
    data = np.zeros((nb, rec.eit_model.fem.elems.shape[0]))
    eit_images = []
    for i in range(nb):
        raw_voltage = X_data[i, :].reshape((16, 16))
        raw_voltage = np.concatenate((raw_voltage, np.zeros_like(raw_voltage)), axis=1)
        raw_voltage = raw_voltage.reshape((16, 32))

        ref_frame = EITFrameMeasuredChannelVoltage(np.zeros_like(raw_voltage), f"refFrame {i}")
        meas_frame = EITFrameMeasuredChannelVoltage(raw_voltage, f"measFrame {i}")
        d = EITReconstructionData(ref_frame, meas_frame)
        rec.rec_process(d)
        eit_img, _, _ = rec.imaging_results()
        eit_images.append(eit_img)
        data[i, :] = eit_img.data.flatten()
    return data, eit_images

def eval_pipeline(dir_path: str = '', max_true_images=10, save_path: str = 'C:/Chen/EIT/eit_ai/Image'):
    rec = set_pyeit()

    logger.info('### Start evaluation with StandardScaler normalization ###')
    
    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    fwd_model = ws.getattr_dataset('fwd_model')
    sim=ws.getattr_dataset('sim')
    X_data, true_img_data = ws.extract_samples(dataset_part='test', idx_samples='all')
    X_data = X_data[:max_true_images]
    true_img_data = true_img_data[:max_true_images]

    jac_data, eit_images = rec_image(rec, X_data, nb=max_true_images)

    nn_img_data = ws.get_prediction(metadata)
    nn_img_data = nn_img_data[:max_true_images].reshape(true_img_data.shape)

    logger.info('Applying StandardScaler normalization...')
    true_img_data = standard_scaler(true_img_data)
    jac_data = standard_scaler(jac_data)
    nn_img_data = standard_scaler(nn_img_data)

# === 组织成 ImageDataset
    img_data1 = []
    img_data1.append(ImageDataset(true_img_data, 'True Image', fwd_model))
    img_data1.append(ImageDataset(nn_img_data, 'CNN Predicted', fwd_model))

   

    # === 截断数量，保证数据对齐
    img_data1 = trunc_img_data_nb_samples(img_data1, max_nb=max_true_images)
    
    # === 计算评估指标
    results1 = compute_eval(img_data1)
    

# 保存 CSV
    cnn_output_dir = "C:/Chen/metrics_result/CNN"
    
    
    os.makedirs(cnn_output_dir, exist_ok=True)
    
    for res in results1:
        res.save(file_path=cnn_output_dir, export_csv=True)
    #output CSV

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    root_folder = os.path.join(save_path, timestamp)
    os.makedirs(root_folder, exist_ok=True)

    true_image_folder = os.path.join(root_folder, 'TrueImages')
    reconstructed_image_folder = os.path.join(root_folder, 'ReconstructedImages')
    predicted_image_folder = os.path.join(root_folder, 'PredictedImages')
    os.makedirs(true_image_folder, exist_ok=True)
    os.makedirs(reconstructed_image_folder, exist_ok=True)
    os.makedirs(predicted_image_folder, exist_ok=True)



    #logger.info('Saving True Images...')
    #for i in range(max_true_images):
       # fig, ax = plt.subplots(1, 1)
      #  tri, pts, data = get_elem_nodal_data(fwd_model, true_img_data[i])
      #  im = ax.tripcolor(
      #      pts[:, 0], pts[:, 1], tri, np.real(data['nodes_data']),
      #      shading='flat', vmin=-2, vmax=2
      #  )
      #  ax.set_title(f"True Image #{i + 1}")
      #  ax.axis("equal")
      #  fig.colorbar(im, ax=ax)

      #  file_path = os.path.join(true_image_folder, f'TrueImage_{i + 1}.png')
      #  plt.savefig(file_path, dpi=300, bbox_inches='tight')
       # plt.close(fig)

    #logger.info('Saving Reconstructed Images...')
    #for i in range(max_true_images):
        #fig, ax = plt.subplots(1, 1)
        #img_graph = EITImage2DPlot()
        #img_graph.set_options(show_electrode=False, show_title=True, show_axis=False)

        #eit_images[i].data = jac_data[i]
        #img_graph.plot(fig, ax, eit_images[i])

        #file_path = os.path.join(reconstructed_image_folder, f'ReconstructedImage_{i + 1}.png')
        #plt.savefig(file_path, dpi=300, bbox_inches='tight')
        #plt.close(fig)

    logger.info('Saving Predicted Images...')
    for i in range(max_true_images):
        fig, ax = plt.subplots(1, 1)
        tri, pts, data = get_elem_nodal_data(fwd_model, nn_img_data[i])
        im = ax.tripcolor(
            pts[:, 0], pts[:, 1], tri, np.real(data['nodes_data']),
            shading='flat', vmin=-2, vmax=2
        )
        ax.set_title(f"Predicted (CNN) Image #{i + 1}")
        ax.axis("equal")
        fig.colorbar(im, ax=ax)

        file_path = os.path.join(predicted_image_folder, f'PredictedImage_{i + 1}.png')
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    logger.info(f"All images saved to {root_folder}")
    return true_img_data, jac_data, nn_img_data

if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    main_log()
    change_level_logging(logging.INFO)

    save_path = 'C:/Chen/EIT/eit_ai/Image'
    true_images, jac_images, cnn_images = eval_pipeline('', max_true_images=1000, save_path=save_path)
    plt.show()
