import re
from pathlib import Path
from dataclasses import dataclass
from itertools import chain

import numpy as np
import numpy.typing as npt
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

START, STOP = 0, 1

@dataclass
class Trial:
    trial_num: int
    bin_size_ms: int
    threshold_crossings: npt.NDArray
    spike_band_power: npt.NDArray
    cue: str
    n_samples: int
    timestamp_start: float
    timestamp_stop: float

    def features(self):
        return np.hstack([self.threshold_crossings, self.spike_band_power])

class Block:
    
    def __init__(self, 
                 block_filepath: Path,
                 cue_time_ms: int=1400, # Variable in our case,
                 go_time_ms: int=1500):

        if not block_filepath.exists():
            raise ValueError(f'{str(block_filepath)} does not exist')

        self.filename = block_filepath.name
        self.dir = block_filepath.parent
        block_num = re.search(r'block_(\d+)', self.filename).group(1)
        self.block_num = int(block_num) if block_num else 'unknown block num'
        
        self.cue_time_ms = cue_time_ms
        self.go_time_ms = go_time_ms

        block = loadmat(block_filepath)
        block = {k: v.squeeze() for k, v in block.items() if '__' not in k}  # Remove unnecessary dims and keys added by matlab

        # Load features
        self.threshold_crossings = block['binned_neural_threshold_crossings'].astype(float)
        self.spike_band_power = block['binned_neural_spike_band_power'].astype(float)

        # Extract block info
        self.bin_size_ms = int(block['bin_size'])
        self.cues = [cue.strip() for cue in block['cue']]
        self.unique_classes = set(self.cues)
        self.n_trials = len(self.cues)
        self.n_classes = len(self.unique_classes)
        self.n_samples, self.n_electrodes = self.threshold_crossings.shape
        self.zscore_apply_per_trial = False

        self.cue_idc, self.cue_timestamps = self.get_trial_indices(block, phase='cue')      # cue to go
        self.go_idc, self.trial_timestamps = self.get_trial_indices(block, phase='go')  # go cue to end

        # Save the block mean and std, from start first trial to end of last trial
        first_trial_start = self.cue_idc[0, 0]
        last_trial_stop = self.go_idc[-1, -1]
        self.block_mean_threshold_crossings = self.threshold_crossings[first_trial_start:last_trial_stop, :].mean(axis=0)
        self.block_std_threshold_crossings = self.threshold_crossings[first_trial_start:last_trial_stop, :].std(axis=0)
        self.block_mean_spike_band_power = self.spike_band_power[first_trial_start:last_trial_stop, :].mean(axis=0)
        self.block_std_spike_band_power = self.spike_band_power[first_trial_start:last_trial_stop, :].std(axis=0)

        # Your data will be here after extract_trials/extract_blocks
        self.trials = []
        self.block = []
  
    def __repr__(self):
        return f'Block({self.block_num})'

    def __str__(self):
        return f'Block({self.block_num})'

    def preprocess(self, 
                   smooth_width_bins: int=0,
                   electrodes_to_remove: list[int]=[],
                   electrodes_to_zero: list[int]=[]):
        ''' z-scoring happens at extraction, because it needs to happen after compression: if before, the 
            threshold crossings will be summed, offsetting the mean.'''


        if smooth_width_bins > 0:
            self.threshold_crossings = gaussian_filter(self.threshold_crossings, sigma=smooth_width_bins, axes=0)
            self.spike_band_power = gaussian_filter(self.spike_band_power, sigma=smooth_width_bins, axes=0)

        self.remove_electrodes(electrodes_to_zero, electrodes_to_remove)

    def extract_trials(self,
                       phase: str,  # rest, go or cue
                       compression_factor: int=1,
                       zscore: str='block',
                       start_offset_bins: int=0,
                       end_offset_bins: int=0):

        if phase not in ['rest', 'cue', 'go']:
            raise ValueError(f'supplied phase <{phase}> unknown. Use <go> or <cue>')

        if zscore not in ['block', 'trial', 'none']:
            raise ValueError(f'supplied zscore method <{zscore}> is not a valid option. Please use: <block> or <trial>.')
        
        # This is here, because block mean and std is different if data is compressed, and compression factor is supplied here.
        thx_block_mean, thx_block_std = self.get_block_mean_and_std(self.threshold_crossings, self.cue_idc[0, 0], self.go_idc[-1, -1], compression_factor, 'sum')
        sbp_block_mean, sbp_block_std = self.get_block_mean_and_std(self.spike_band_power, self.cue_idc[0, 0], self.go_idc[-1, -1], compression_factor, 'sum')

        # adjust the trial idc for offsets
        match phase:
            case 'go':
                trial_idc = self.go_idc
            case 'cue':
                trial_idc = self.cue_idc
            case 'rest':
                # NOTE: currently not functional
                trial_idc = self.rest_idc

        assert (trial_idc[0, 0] + start_offset_bins) >= 0, 'negative offset'
        trial_idc[:, 0] = trial_idc[:, 0] + start_offset_bins
        trial_idc[:, 1] = trial_idc[:, 1] + end_offset_bins

        trial_lengths = np.diff(trial_idc, axis=1)
        n_samples_per_trial = trial_lengths.min()
        trial_idc[:, STOP] = trial_idc[:, START] + n_samples_per_trial

        # Select the trials
        trials = []
        for trial_num, (start, stop, cue, timestamps) in enumerate(zip(trial_idc[:, START],
                                                                       trial_idc[:, STOP], 
                                                                       self.cues,
                                                                       self.trial_timestamps)):
            trial = Trial(trial_num,
                          int(self.bin_size_ms * compression_factor),
                          self.threshold_crossings[start:stop, :],
                          self.spike_band_power[start:stop, :],
                          cue,
                          self.threshold_crossings[start:stop, :].shape[0],
                          timestamps[START],
                          timestamps[STOP])


            if compression_factor > 1:
                extra_samples = n_samples_per_trial % compression_factor
                if extra_samples:
                    trial.threshold_crossings = trial.threshold_crossings[:-extra_samples, :]
                    trial.spike_band_power = trial.spike_band_power[:-extra_samples, :]

                trial.threshold_crossings = np.sum(trial.threshold_crossings.T.reshape(self.n_electrodes, -1, compression_factor), axis=2).T
                trial.spike_band_power = np.mean(trial.spike_band_power.T.reshape(self.n_electrodes, -1, compression_factor), axis=2).T

            # Z-score
            if zscore=='block':
                trial.threshold_crossings = (trial.threshold_crossings - thx_block_mean) / (thx_block_std + 1e-8)
                trial.spike_band_power = (trial.spike_band_power - sbp_block_mean) / (sbp_block_std + 1e-8)

            elif zscore=='trial':
                trial.threshold_crossings = (trial.threshold_crossings - trial.threshold_crossings.mean(axis=0)) / trial.threshold_crossings.std(axis=0)
                trial.spike_band_power = (trial.spike_band_power - trial.spike_band_power.mean(axis=0)) / trial.spike_band_power.std(axis=0)

            trials.append(trial)

        return trials, trial_idc

    def get_block_mean_and_std(self, arr, start, end, compression, compression_method):

        arr = arr[start:end, :]

        if compression > 1:
            agg_func = np.sum if compression_method == 'sum' else np.mean
            arr = agg_func(arr.T.reshape(self.n_electrodes, -1, compression), axis=2).T

        return arr.mean(axis=0), arr.std(axis=0)

    def get_trial_indices(self, block, phase):
            
        if phase == 'go':
            trial_starts = block['go_cue_nsp_neural_time']
            trial_ends = block['trial_end_nsp_neural_time']
        elif phase == 'cue':
            trial_starts = block['trial_start_nsp_neural_time']
            trial_ends = [start + self.cue_time_ms * 1e6 for start in trial_starts]  # excludes the variable part of cue
        elif phase == 'rest':
            # We are extracting the intertrial period, so we need to correct the timestamps. The resulting number of rest trials is n_trials - 1
            trial_starts = block['trial_end_nsp_neural_time']
            trial_ends = block['trial_start_nsp_neural_time']
        else:
            raise ValueError(f'supplied phase <{phase}> unknown. Use <go> or <cue>.')

        # find the closest neural timestamp to the trial_start/stop timestamps
        binned_timestamps = block['binned_neural_nsp_timestamp'].squeeze()
        idc_start = np.searchsorted(binned_timestamps, trial_starts, side='left')
        idc_end = np.searchsorted(binned_timestamps, trial_ends, side='right')

        # return a matrix of n_trials x [start_index, end_index]
        trial_idc = np.vstack([idc_start, idc_end]).T.astype(int)
        trial_timestamps = np.vstack([trial_starts, trial_ends]).T

        # Remove invalid trials
        trials_to_remove = np.zeros(self.n_trials)
        trials_to_remove = np.logical_or(trials_to_remove,
                                         block['trial_paused_by_CNRA'],
                                         block['trial_timed_out']).astype(bool).squeeze()

        trial_idc = trial_idc[~trials_to_remove, :]
        trial_timestamps = trial_timestamps[~trials_to_remove, :]

        assert np.all(np.diff(trial_idc) > 0), 'number of trial start and ends is equal, but at least one trial_end is earlier the corresponding trial start'
        
        return trial_idc, trial_timestamps

    def remove_electrodes(self,
                    electrodes_to_zero: list[int],
                    electrodes_to_exclude: list[int],
                    ):

        self.threshold_crossings[:, electrodes_to_zero] = 0
        self.threshold_crossings = np.delete(self.threshold_crossings, electrodes_to_exclude, axis=1)

        self.spike_band_power[:, electrodes_to_zero] = 0
        self.spike_band_power = np.delete(self.spike_band_power, electrodes_to_exclude, axis=1)

def format_trials_into_3d(trials: list[Trial]):
    # Generate 3D matrix of trials x bins x features from a list of Trials

    # there is is some variation where some trials are one bin longer or shorter,
    # in order to stack them, all need to be the same size. Thus we shorted all 
    # trials to the shortest trial length
    trial_size = [trial.n_samples for trial in trials]
    new_size = min(trial_size)

    all_trials = []
    all_cues = np.array([])
    for trial in trials:
        all_cues = np.append(all_cues, trial.cue)
        all_trials.append(trial.features()[:new_size, :])

    print(f'Shortened all trials to {min(trial_size)} (max size = {max(trial_size)})')

    return np.stack(all_trials), all_cues

def _ms_to_bins(ms, bin_size_ms=10):
    return int(ms / bin_size_ms)

def load_blocks(filepaths: list[Path],
                trials_to_remove: list=[],
                electrodes_to_remove: list=[],
                electrodes_to_zero: list=[],
                bin_size_ms: int=10,
                compression_factor: int=1,
                smooth_width_ms: int=80,
                cue_start_offset_ms: int=0,
                cue_duration_ms: int=1400,
                go_start_offset_ms: int=0,
                go_end_offset_ms: int=0,
                go_duration_ms: int=1500,
                zscore='block'
                ):

    fs = 1000 / bin_size_ms

    blocks = []
    for filepath in filepaths:
        block = Block(filepath, cue_time_ms=cue_duration_ms, go_time_ms=go_duration_ms)
        block.threshold_crossings = block.threshold_crossings * fs   # Map to firing rates
        block.preprocess(smooth_width_bins=_ms_to_bins(smooth_width_ms),
                         electrodes_to_remove=electrodes_to_remove,
                         electrodes_to_zero=electrodes_to_zero)
        blocks.append(block)

    trials_cue = []
    trials_go = []
    for block in blocks:
        t_cue, _ = block.extract_trials('cue',
                                        compression_factor=compression_factor,
                                        zscore=zscore,
                                        start_offset_bins=_ms_to_bins(cue_start_offset_ms))
        trials_cue.append(t_cue)

        t_go, _ = block.extract_trials('go',
                                       compression_factor=compression_factor,
                                       zscore=zscore,
                                       start_offset_bins=_ms_to_bins(go_start_offset_ms),
                                       end_offset_bins=_ms_to_bins(go_end_offset_ms))

        for t in t_go:
            assert t.threshold_crossings.size > 0, 'no trials'

        trials_go.append(t_go)

    trials_cue = list(chain(*trials_cue))
    trials_cue, cues = format_trials_into_3d(trials_cue)

    trials_go = list(chain(*trials_go))
    trials_go, cues = format_trials_into_3d(trials_go)

    return trials_cue, trials_go, cues
