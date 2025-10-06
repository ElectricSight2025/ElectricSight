import os
import datetime
import logging
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from eit_ai.draw_data import get_elem_nodal_data
from eit_ai.raw_data.raw_samples import reload_samples
from eit_ai.raw_data.matlab import MatlabSamples
from eit_ai.raw_data.load_eidors import load_eidors_solution
from eit_ai.train_utils.metadata import reload_metadata
from eit_ai.train_utils.select_workspace import select_workspace

logger = logging.getLogger(__name__)

BASE_OUTPUT_DIR = r'C:\Chen\EIT\eit_ai\GN_image'
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(BASE_OUTPUT_DIR, current_time)
os.makedirs(output_dir, exist_ok=True)

def eval_pipeline(dir_path: str = '', num_images: int = 5):
    logger.info('### Start GN-only evaluation (No additional normalization) ###')

    metadata = reload_metadata(dir_path=dir_path)
    raw_samples = reload_samples(MatlabSamples(), metadata)
    ws = select_workspace(metadata)
    ws.load_model(metadata)
    ws.build_dataset(raw_samples, metadata)

    fwd_model = ws.getattr_dataset('fwd_model')

    # 加载 GN 数据（已在 load_eidors_solution 内完成预处理）
    eidors_img_data = load_eidors_solution(metadata=metadata, initialdir=os.path.split(metadata.raw_src_file[0])[0])
    gn_img_data = eidors_img_data[0][0]

    num_images = min(num_images, gn_img_data.shape[0])

    gn_folder = os.path.join(output_dir, 'TVImages')              #change title
    os.makedirs(gn_folder, exist_ok=True)

    for i in range(num_images):
        fig, ax = plt.subplots(1, 1)
        tri, pts, data = get_elem_nodal_data(fwd_model, gn_img_data[i])

        im = ax.tripcolor(
            pts[:, 0], pts[:, 1], tri, np.real(data['nodes_data']),
            shading='flat',
            cmap='viridis',  #'seismic',
            norm=mcolors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
        )

        ax.set_title(f"TV_Image #{i+1} (No Additional Normalization)")   #change title
        ax.axis("equal")
        fig.colorbar(im, ax=ax, extend='both')

        save_path = os.path.join(gn_folder, f"TVImage_{i+1}.png")        #change title
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

    logger.info(f"TV_images saved to {gn_folder}")                        #change title

if __name__ == "__main__":
    from glob_utils.log.log import change_level_logging, main_log
    main_log()
    change_level_logging(logging.DEBUG)

    dir_path = ''
    eval_pipeline(dir_path, num_images=1000)

    plt.show()

