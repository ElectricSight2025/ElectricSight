import os
import numpy as np
from eit_ai.raw_data.raw_samples import RawSamples

class InMemorySamples(RawSamples):
    def __init__(self, Xinorm_NCL: np.ndarray, Ydiff_N: np.ndarray):
        super().__init__()
        self._Xinorm = Xinorm_NCL
        self._Ydiff  = Ydiff_N

    def load(self, file_path: str = None, nb_samples: int = 0, data_sel=None, time: str = None):
        X = self._Xinorm
        Y = self._Ydiff

        if nb_samples and nb_samples > 0 and nb_samples < X.shape[0]:
            X = X[:nb_samples]
            Y = Y[:nb_samples]

        self.X = X
        self.Y = Y
        self.samples = {'Xinorm': X, 'Ydiff': Y}
        self.dataset = {}
        self.fwd_model = {}
        self.user_entry = {}
        self.setup = {}
        self.sim = {}

        self.nb_samples = X.shape[0]
        self.file_path = file_path or 'in-memory'
        self.dir_path = os.path.dirname(self.file_path) if isinstance(self.file_path, str) else ''
        self.loaded = True
