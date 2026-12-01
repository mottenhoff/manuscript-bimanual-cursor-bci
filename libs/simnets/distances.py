# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numba
import numpy as np
from sklearn.manifold import (
    Isomap,
    MDS,
    TSNE,
)


@numba.njit()
def vpSpikeTimeDist(s1, s2, s1_size, s2_size, q):
    scr = np.zeros((s1_size+1, s2_size+1))
    scr[:, 0] = np.arange(0, s1_size+1)
    scr[0, :] = np.arange(0, s2_size+1)

    if s1_size > 0 and s2_size > 0:
        for i in range(1, s1_size+1):
            for j in range(1, s2_size+1):
                scr[i, j] = min(scr[i-1, j]+1, scr[i, j-1]+1)
                scr[i, j] = min(scr[i, j], scr[i-1, j-1] +
                                (q * np.abs(s1[i - 1] - s2[j - 1])))
    return scr[s1_size, s2_size]


st_distances = {
    'victor-purpura': vpSpikeTimeDist,
}

named_projections = {
    'Isomap': Isomap,
    'MDS': MDS,
    'TSNE': TSNE,
}
