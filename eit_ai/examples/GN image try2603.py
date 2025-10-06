import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import datetime
import logging
import matplotlib.pyplot as plt
from eit_ai.draw_data import get_elem_nodal_data
from eit_ai.eval_utils import ImageDataset
from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.raw_data.load_eidors import load_eidors_solution
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace

logger = logging.getLogger(__name__)

# 指定保存路径
BASE_OUTPUT_DIR = r'C:\Chen\EIT\eit_ai\GN_image'

# 生成当前时间命名的文件夹
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(BASE_OUTPUT_DIR, current_time)  # 文件保存在指定目录下
os.makedirs(output_dir, exist_ok=True)  # 确保目录存在


def eval_pipeline(dir_path: str = '', num_images: int = 5):
    """
    仅绘制和保存 GN 图像，每个图单独保存，图像清晰。
    """
    logger.info('### Start GN-only evaluation ###')

    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    fwd_model = ws.getattr_dataset('fwd_model')

    # 加载 GN 图像数据
    eidors_img_data = load_eidors_solution(metadata=metadata, initialdir=os.path.split(metadata.raw_src_file[0])[0])
    gn_img_data = eidors_img_data[0][0]  # GN图像的 ndarray

    # 限定数量
    num_images = min(num_images, gn_img_data.shape[0])

    # 创建 GN 图像保存文件夹
    gn_folder = os.path.join(output_dir, 'GNImages')
    os.makedirs(gn_folder, exist_ok=True)

    for i in range(num_images):
        fig, ax = plt.subplots(1, 1)
        tri, pts, data = get_elem_nodal_data(fwd_model, gn_img_data[i])
        im = ax.tripcolor(pts[:, 0], pts[:, 1], tri, np.real(data['nodes_data']), shading='flat')
        ax.set_title(f"GN Image #{i+1}")
        ax.axis("equal")
        fig.colorbar(im, ax=ax)
        plt.savefig(os.path.join(gn_folder, f"GNImage_{i+1}.png"))
        plt.close(fig)

    logger.info(f"GN images saved to {gn_folder}")


if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    from glob_utils.directory.utils import get_POSIX_path

    main_log()
    change_level_logging(logging.DEBUG)

    dir_path = ''
    eval_pipeline(dir_path, num_images=5)

    plt.show()