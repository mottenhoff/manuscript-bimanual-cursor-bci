# Author: Nick Tolley <nicholas_tolley@brown.edu>

import numpy as np
import matplotlib.pyplot as plt
import numba
from numba.typed import List

from sklearn.base import BaseEstimator
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
from .distances import st_distances, named_projections


class SIMNETS(BaseEstimator):
    """SIMNETS

    Parameters
    ----------
    st_dist : str (optional, default 'victor-purpura')
        Function used to calculate spike train distances.
        Available methods:
            * victor-purpura (kwargs = {q: int})
            * isi (kwargs = ...)
    unit_dist : str (optional, default 'correlation')
        Function used to calculate distance between spike train
        similarity matrices. Utilizes methods from
        sklearn.spatial.distance. Available metrics:
            * braycurtis
            * canberra
            * chebyshev
            * cityblock
            * correlation
            * cosine
            * euclidean
            * jensenshannon
            * mahalanobis
            * minkowski
            * seuclidean
            * sqeuclidean
            * wminkowski
    projection : str (optional, default 'TSNE')
        Function used to project unit similarity matrix into a
        low dimensional embedding. Utilizes methods from
        sklearn.manifold. Available methods:
            * Isomap
            * MDS
            * TSNE

    Methods
    -------
    fit()

    plot()

    Attributes
    ----------
    trial_sim : list : None
        List of single neuron SSIMS maps flattened

    d_ensemble : array like  : None
        Single neuron SSIMS maps concatenated to form a matrix
        of shape (num_trials, num_trials * num_units)

    """

    def __init__(self, st_dist='victor-purpura', unit_dist='correlation',
                 projection='TSNE', q=30, pdist_args=None, parallel=False):
        self.st_dist = st_dist
        self.unit_dist = unit_dist
        self.projection = projection

        self.num_units = None
        self.num_trials = None
        self.trial_sim = list()
        self.d_ensemble = list()
        self.unit_sim = None
        self.simnets_points = None
        self.ssims_points = None

        self.q = q
        self.pdist_args = pdist_args
        self.parallel = parallel

        self.st_distance_func = st_distances[self.st_dist]

        self.trial_func = self._make_trial_func(self.st_distance_func, self.q)

        fake_st_data = self._get_typed_st_data([[[1.0, 2.0], [2.0, 3.0]]])

        # Run on fake data to compile
        _ = self.trial_func(fake_st_data)

        self._validate_params()

    def fit(self, st_data):
        """Calculate neuron-neuron similarity and low dimensional embedding.
        Parameters
        ----------
        st_data : list (n_units) of list (n_trials) of list (n_spikes)
                  of float.
            Spike train data. The outer list corresponds to each neuron.
            The inner list contains the neuron's spike trains for each trial.
        """
        self._validate_spike_trains(st_data)
        self._validate_params()
        self.d_ensemble = list()
        self.trial_sim = list()

        typed_st_data = self._get_typed_st_data(st_data)

        d_ensemble = self.trial_func(typed_st_data)

        for d in d_ensemble:
            self.trial_sim.append(d.reshape(-1, 1).squeeze())
            self.d_ensemble.append(d)
        self.trial_sim = np.array(self.trial_sim)
        self.d_ensemble = np.concatenate(self.d_ensemble, axis=1)

        if self.pdist_args is None:
            self.unit_sim = squareform(
                pdist(np.array(self.trial_sim), self.unit_dist))
        else:
            self.unit_sim = squareform(
                pdist(np.array(self.trial_sim), self.unit_dist), *self.pdist_args)

    def project(self, projection_args=None, projection_type='simnets'):

        # for i, unit in enumerate(self.trial_sim):
        #     is_not_finite = ~np.isfinite(unit)
        #     if sum(is_not_finite) > 0:
        #         print(i)

        if self.trial_sim is None:
            raise ValueError('SIMNETS.fit() must be run before'
                             'projecting with SIMNETS.project')

        projection_func = named_projections[self.projection]
        if projection_args is None:
            projection_args = {'metric': self.unit_dist}
            model = projection_func(**projection_args)
        else:
            projection_args['metric'] = self.unit_dist
            model = projection_func(**projection_args)

        if projection_type == 'simnets':
            self.simnets_points = model.fit_transform(self.trial_sim)

            # for it, t in enumerate(self.trial_sim):
            #     r = all([i == np.float64 for i in t])
            #     if not r:
            #         print(it)

            return
        elif projection_type == 'ssims':
            self.ssims_points = model.fit_transform(self.d_ensemble)
            return
        elif projection_type == 'both':

            self.simnets_points = model.fit_transform(self.trial_sim)
            self.ssims_points = model.fit_transform(self.d_ensemble)
            return
        else:
            raise ValueError('projection_type must be simnets, ssims, or both')

    def plot(self, projection_type='simnets'):
        """Plot low dimension projection of neuron-neuron similarity matrix."""
        if self.unit_sim is None:
            raise Exception('SIMNETS.fit() must be called before plotting.')

        if projection_type == 'simnets':
            plot_points = self.simnets_points
        elif projection_type == 'ssims':
            plot_points = self.ssims_points            
        else:
            raise ValueError('projection_type must be simnets, ssims')

        if plot_points is None:
            raise ValueError('SIMNETS.project() must be run with'
                             f'projection_type {projection_type}')

        plt.scatter(plot_points[:, 0], plot_points[:, 1])
        plt.xlabel(f'{projection_type}1'), plt.ylabel(f'{projection_type}2')

    def _validate_spike_trains(self, st_data):
        num_units = len(st_data)
        trial_counts = [len(st_data[idx]) for idx in range(num_units)]
        for unit_data in st_data:
            for trial_data in unit_data:
                if not np.all(np.array(trial_data) > 0):
                    raise AssertionError('All spike times must be positive')

        # Ensure same number of trials across neurons
        if not np.all(np.array(trial_counts) == trial_counts[0]):
            raise ValueError

        self.num_trials = trial_counts[0]
        self.num_units = num_units

    def _validate_params(self):
        for param in [self.st_dist, self.unit_dist, self.projection]:
            if not isinstance(param, str):
                raise ValueError

    def _make_trial_func(self, st_dist_func, q):
        @numba.njit(parallel=self.parallel)
        def TrialSimilarityMatrix(st_data, q=q):
            num_units = len(st_data)
            num_trials = len(st_data[0])

            trial_similarity_matrix = np.zeros((num_units, num_trials, num_trials))
            for unit_idx in numba.prange(num_units):
                
                length_list = [len(st_data[unit_idx][t_idx]) for t_idx in range(num_trials)]
                for t1 in range(num_trials):
                    for t2 in range(t1 + 1, num_trials):
                        d = st_dist_func(st_data[unit_idx][t1], st_data[unit_idx][t2],
                                         length_list[t1], length_list[t2], q)
                        trial_similarity_matrix[unit_idx, t1, t2] = d
                        trial_similarity_matrix[unit_idx, t2, t1] = d

            return trial_similarity_matrix
        return TrialSimilarityMatrix

    def _get_typed_st_data(self, st_data):
        typed_st_data = List()
        for unit_idx in range(len(st_data)):
            typed_unit_data = List()
            for trial_idx in range(len(st_data[unit_idx])):
                if len(st_data[unit_idx][trial_idx]) != 0:
                    typed_unit_data.append(List(st_data[unit_idx][trial_idx]))
                else:
                    typed_unit_data.append(List.empty_list(numba.float64))
            typed_st_data.append(typed_unit_data)

        return typed_st_data
