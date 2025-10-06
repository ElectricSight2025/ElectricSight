from numpy import ndarray
from eit_ai.draw_3d import *
from eit_ai.draw_3d import plot_3d_compare_samples
from eit_ai.draw_data import *
import matplotlib.pyplot as plt
from eit_ai.eval_utils import ImageDataset, compute_eval, trunc_img_data_nb_samples

from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace
from eit_model.model import EITModel
from eit_model.data import EITFrameMeasuredChannelVoltage
from eit_model.reconstruction import EITReconstruction, EITReconstructionData
from eit_model.solver_pyeit import PyEitRecParams, SolverPyEIT
from eit_model.plot import EITImage2DPlot
from eit_model.imaging import build_EITImaging
import logging

logger = logging.getLogger(__name__)


def set_pyeit(model_path: str = None) -> EITReconstruction:
    params = PyEitRecParams(
        mesh_generation_mode_2D=True,
        normalize=False,  # true data are already normalized
        background=10
    )

    rec = EITReconstruction()
    eit_mdl = EITModel()
    eit_mdl.load_defaultmatfile()
    eit_mdl.set_refinement(0.02)
    rec.eit_model = eit_mdl
    rec.init_solver(SolverPyEIT, params)
    rec.imaging = build_EITImaging(eit_imaging="Time difference imaging", transform="Real", show_abs=False)

    return rec


def rec_image(rec: EITReconstruction, X_data: ndarray, nb: int = 1000) -> ImageDataset:
    rec.enable_rec()
    data = np.zeros((nb, rec.eit_model.fem.elems.shape[0]))
    for i in range(nb):
        raw_voltage = X_data[i, :]
        logger.info(f"{raw_voltage=}")
        raw_voltage = raw_voltage.reshape((16, 16))
        raw_voltage = np.concatenate((raw_voltage, np.zeros_like(raw_voltage)), axis=1)
        raw_voltage = raw_voltage.reshape((16, 32))
        ref_frame = EITFrameMeasuredChannelVoltage(np.zeros_like(raw_voltage), f"refFrame {i}")
        meas_frame = EITFrameMeasuredChannelVoltage(raw_voltage, f"measFrame {i}")
        d = EITReconstructionData(ref_frame, meas_frame)
        rec.rec_process(d)
        eit_img, _, _ = rec.imaging_results()
        data[i, :] = eit_img.data.reshape((1, -1))

    fwd_model = {
        'elems': eit_img.elems,
        'nodes': eit_img.nodes,
    }
    sim = {}

    return ImageDataset(np.array(data).reshape(nb, -1), "PyEIT", fwd_model, sim)


def plot(img_rec):
    fig, ax = plt.subplots(1, 1)
    img_graph = EITImage2DPlot()
    img_graph.plot(fig, ax, img_rec)
    plt.show(block=False)


def eval_pipeline(dir_path: str = ''):
    rec = set_pyeit()

    logger.info('### Start standard evaluation ###')

    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    img_data = []
    fwd_model = ws.getattr_dataset('fwd_model')
    sim = ws.getattr_dataset('sim')
    true_data, true_img_data = ws.extract_samples(dataset_part='test', idx_samples='all')
    img_data.append(ImageDataset(true_img_data, 'True image', fwd_model, sim))
    logger.info(f'Real perm shape: {true_img_data.shape}')
    logger.info(f'Data shape: {true_data.shape}')

    pyEIT_dataset = rec_image(rec, true_data, nb=5)
    img_data.append(pyEIT_dataset)

    nn_img_data = ws.get_prediction(metadata)
    nn_img_data = nn_img_data.reshape(true_img_data.shape)
    logger.info(f'Predicted perm shape: {nn_img_data.shape}')
    img_data.append(ImageDataset(nn_img_data, 'NN Predicted image', fwd_model, sim))

    img_data = trunc_img_data_nb_samples(img_data, max_nb=5)
    results = compute_eval(img_data)

    for result in results:
        logger.info(f"Evaluation Result: {result}")

    plot_eval_results(results, axis='linear')
    plot_compare_samples(image_data=img_data, nb_samples=5, orient=Orientation.Portrait)


if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    import logging

    main_log()
    change_level_logging(logging.INFO)

    eval_pipeline('')
    plt.show()