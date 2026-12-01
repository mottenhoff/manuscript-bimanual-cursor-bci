import numpy as np

N_ELECTRODES = 384
N_ELECTRODES_LEFT_HS = 256
N_ELECTRODES_RIGHT_HS = 128
N_ELECTRODES_PER_ARRAY = 64
N_ARRAYS = 6
ARRAY_SHAPE = (8, 8)

all_channels = {'all': np.arange(N_ELECTRODES)}

array_names = ['v6d', 'mv6d', 'md6d', 'd6d', 'rl6d', 'rm6d']
arrays_left_hs = ['v6d', 'mv6d', 'md6d', 'd6d']
arrays_right_hs = ['rl6d', 'rm6d']

arrays = {'v6d':  np.arange(0, 64),
          'mv6d': np.arange(64, 128),
          'md6d': np.arange(128, 192),
          'd6d':  np.arange(192, 256),
          'rl6d': np.arange(256, 320),
          'rm6d': np.arange(320, 384)}

hemisphere = {'left':  np.arange(0, 256),
              'right': np.arange(256, 384)}
