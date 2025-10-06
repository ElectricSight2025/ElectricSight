

import os
import logging

from glob_utils.file.utils import FileExt, OpenDialogFileCancelledException
from numpy import ndarray
from eit_ai.raw_data.matlab import load_mat_file
from eit_ai.train_utils.metadata import MetaData
from eit_ai.train_utils.dataset import scale_preprocess

logger = logging.getLogger(__name__)

################################################################################
# Loading of Eidors solution
################################################################################
def standard_scaler(data: ndarray) -> ndarray:
    """
    每个样本做标准化：均值归0，标准差归1
    """
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True) + 1e-8
    return (data - mean) / std

def load_eidors_solution(
    metadata: MetaData, 
    initialdir: str = None, 
    var_name: str = 'elem_data'
) -> list[list[ndarray, str]]:
    """Load EIDORS solutions, apply StandardScaler normalization"""

    pred_eidors = []
    try:
        for i in range(1):
            title = f'Select {FileExt.mat}-file of eidors solution #{i+1}'
            pred, file_path = load_mat_file(initialdir=initialdir, title=title)
            file_name = os.path.splitext(os.path.split(file_path)[1])[0]

            # 取出 EIDORS 差分成像数据
            elem_data = pred[var_name].T

            # 标准化
            elem_data_std = standard_scaler(elem_data)

            pred_eidors.append([elem_data_std, file_name])

    except OpenDialogFileCancelledException as e:
        logger.info(f'Loading eidors cancelled : ({e})')

    return pred_eidors

                                                                                
if __name__ == "__main__":
    from glob_utils.log.log  import change_level_logging, main_log
    import logging
    main_log()
    change_level_logging(logging.DEBUG)
    file_path='E:/EIT_Project/05_Engineering/04_Software/Python/eit_app/datasets/20210929_082223_2D_16e_adad_cell3_SNR20dB_50k_dataset/2D_16e_adad_cell3_SNR20dB_50k_infos2py.mat'
    # get_matlab_dataset(file_path=file_path, nb_samples2load=10000)
