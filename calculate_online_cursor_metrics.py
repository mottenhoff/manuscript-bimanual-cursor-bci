import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl
import matplotlib.pyplot as plt

from libs import cursor_metrics
from libs import metrics
from libs import loading
from libs import align_block
from libs.pathing import get_savepath_from_metadata

# Formats numpy objects like np.float64 to python floats
# such that it can be serialized into a JSON file.
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def get_first_touch(is_on_target):
    touch = np.where(is_on_target)[0]
    return touch[0] if touch.size > 0 else len(is_on_target)

def get_cursor_movement_metrics(trial,
                                trial_type,
                                is_on_target_left,
                                is_on_target_right,
                                reaction_time_bins):


    left_first_touch = get_first_touch(is_on_target_left)
    right_first_touch = get_first_touch(is_on_target_right)

    if trial_type == 'left':
        stop = left_first_touch
    elif trial_type == 'right':
        stop = right_first_touch
    else:
        stop = min([left_first_touch, right_first_touch])

    if stop < reaction_time_bins:
        metrics_left = {'odc': -1, 'mdc': -1, 'dr': -1, 'me': -1, 'mv': -1}
        metrics_right = {'odc': -1, 'mdc': -1, 'dr': -1, 'me': -1, 'mv': -1}
        return metrics_left, metrics_right

    left_cursor_position = trial[['left_cursor_position_0', 'left_cursor_position_1']].to_numpy()
    left_target_position = trial[1, ['left_target_position_0', 'left_target_position_1']].to_numpy().flatten()
    right_cursor_position = trial[['right_cursor_position_0', 'right_cursor_position_1']].to_numpy()
    right_target_position = trial[1, ['right_target_position_0', 'right_target_position_1']].to_numpy().flatten()
    cursor_radius = trial['left_cursor_radius_0'].to_numpy()[0]
    target_radius = trial['left_target_radius_0'].to_numpy()[0]

    assert left_cursor_position.size > 0, 'no positions!'
    assert right_cursor_position.size > 0, 'no positions!'

    metrics_left = cursor_metrics.get_cursor_metrics(
        left_cursor_position[reaction_time_bins:stop, :],
        left_target_position,
        cursor_radius,
        target_radius
    )
    metrics_right = cursor_metrics.get_cursor_metrics(
        right_cursor_position[reaction_time_bins:stop, :],
        right_target_position,
        cursor_radius,
        target_radius
    )

    return metrics_left, metrics_right

def get_angle_errors(trial: pl.DataFrame,
                     trial_type: str,
                     is_on_target_left,
                     is_on_target_right,
                     reaction_time_bins: int,
                     ):

    assert trial_type in ['left', 'right', 'both'], 'wrong trial_type'


    angle_errors_left = np.apply_along_axis(metrics.angle_between, 1, np.hstack([trial[['data_0', 'data_1']],
                                                                                 trial[['goal_vector_0', 'goal_vector_1']]]))
    angle_errors_right = np.apply_along_axis(metrics.angle_between, 1, np.hstack([trial[['data_2', 'data_3']],
                                                                                 trial[['goal_vector_2', 'goal_vector_3']]]))
    left_touch = get_first_touch(is_on_target_left[1:])
    right_touch = get_first_touch(is_on_target_right[1:])

    if trial_type == 'right':
        left_ae = np.array([-1])
        right_ae = angle_errors_right[reaction_time_bins:right_touch]
        right_ae = np.rad2deg(right_ae)

    if trial_type == 'left':
        right_ae = np.array([-1])
        left_ae = angle_errors_left[reaction_time_bins:left_touch]
        left_ae = np.rad2deg(left_ae)

    if trial_type == 'both':
        first_touch = np.min([left_touch, right_touch])
        if first_touch < reaction_time_bins:
            left_ae = np.array([-1])
            right_ae = np.array([-1])
        else:
            left_ae = angle_errors_left[reaction_time_bins:first_touch]
            right_ae = angle_errors_right[reaction_time_bins:first_touch]
            left_ae = np.rad2deg(left_ae)
            right_ae = np.rad2deg(right_ae)

    assert ~np.any(np.isnan(left_ae)), 'nans in angle errors!'
    assert ~np.any(np.isnan(right_ae)), 'nans in angle errors!'
    assert left_ae.size > 0, 'no values'
    assert right_ae.size > 0, 'no values'

    return left_ae, right_ae

def is_on_target(goal_vector: npt.NDArray,
                 target_radius: npt.NDArray,
                 cursor_radius: npt.NDArray,
                 style='new'):
    if style == 'old':
        return np.linalg.norm(goal_vector, axis=1) < (target_radius)
    else:
        return np.linalg.norm(goal_vector, axis=1) < (target_radius + cursor_radius)

def get_trial_type(is_on_target_left, is_on_target_right):
    if is_on_target_left[1]:
        return 'right'
    if is_on_target_right[1]:
        return 'left'
    return 'both'

def get_time_to_target(is_on_target: npt.NDArray,
                       elapsed_time: npt.NDArray):
    '''time until first touch of target
    If target is not touched, -1 is returned
    '''
    if ~np.any(is_on_target):
        return -1

    idx = np.argmax(is_on_target[1:])
    return elapsed_time[1:][idx]

def get_acquisition_time(elapsed_time) -> float:
    return elapsed_time.max()

def get_trial_metrics(
    block: pl.DataFrame,
    metadata: dict,
    savepath: Path,
    bin_size_ms: int=20,
    reaction_time_ms: int=200,
    smoothing_window_ms: int=0,
    first_n_ms: int=20000,
):

    block = block.filter(block['data_0'].is_not_null())

    # Extract some info
    trial_nums = block['trial_num_0'].to_numpy()

    metrics = []
    trial_boundaries = np.where(np.diff(trial_nums, prepend=0))[0]
    for s, e in zip(trial_boundaries[:-1], trial_boundaries[1:]):
        trial = block[s:e, :]
        trial_num = int(trial['trial_num_0'][5])

        is_on_target_left = is_on_target(trial[['goal_vector_0', 'goal_vector_1']].to_numpy(),
                                         trial['left_target_radius_0'].to_numpy(),
                                         trial['left_cursor_radius_0'].to_numpy(),
                                         style='old' if metadata['session_name'] == 'td23' else 'new')
        is_on_target_right = is_on_target(trial[['goal_vector_2', 'goal_vector_3']].to_numpy(),
                                          trial['right_target_radius_0'].to_numpy(),
                                          trial['right_cursor_radius_0'].to_numpy(),
                                          style='old' if metadata['session_name'] == 'td23' else 'new')
        trial_type = get_trial_type(is_on_target_left, is_on_target_right)
        time_to_target_left = get_time_to_target(is_on_target_left, trial['trial_elapsed_sec_0'].to_numpy())
        time_to_target_right = get_time_to_target(is_on_target_right, trial['trial_elapsed_sec_0'].to_numpy())
        acquisition_time = get_acquisition_time(trial['trial_elapsed_sec_0'][-5:])
        angle_errors_left, angle_errors_right = get_angle_errors(trial, trial_type, is_on_target_left, is_on_target_right, reaction_time_ms//bin_size_ms)
        is_successful = acquisition_time < (20-(bin_size_ms/1000)-0.001)

        cursor_movement_metrics_left, cursor_movement_metrics_right = get_cursor_movement_metrics(trial,
                                                                                                  trial_type,
                                                                                                  is_on_target_left[1:],
                                                                                                  is_on_target_right[1:],
                                                                                                  reaction_time_ms//bin_size_ms)
        cursor_movement_metrics_left.update({'teph': cursor_metrics.target_exits_per_hit(is_on_target_left[1:])})
        cursor_movement_metrics_right.update({'teph': cursor_metrics.target_exits_per_hit(is_on_target_right[1:])})

        trial_metrics = {
            'trial_num': trial_num,
            'trial_type': trial_type,
            'is_successful': is_successful,
            'time_to_target_left': time_to_target_left,
            'time_to_target_right': time_to_target_right,
            'acquisition_time': acquisition_time,
            'angle_errors_left': np.median(angle_errors_left),
            'angle_errors_right': np.median(angle_errors_right),
            'cursor_metrics_left': cursor_movement_metrics_left,
            'cursor_metrics_right': cursor_movement_metrics_right,
        }
        metrics.append(trial_metrics)

    nums = [t['trial_num'] for t in metrics]
    is_success = [t['is_successful'] for t in metrics]
    trial_len = [t['acquisition_time'] for t in metrics]
    successrate = sum(is_success) / len(metrics)

    print('saving to', savepath)
    with open(savepath/'metrics.json', 'w') as f:
        json.dump(metrics, f, cls=NumpyEncoder)
    plt.close('all')

    return

def main(block, metadata):
    savepath = get_savepath_from_metadata(metadata)

    block = align_block.align(block)

    # Variable name changes in later sessions
    if 'data_0' not in block.columns:
        block = block.rename({
            'pred_vel_0': 'data_0',
            'pred_vel_1': 'data_1',
            'pred_vel_2': 'data_2',
            'pred_vel_3': 'data_3',
            
        })

    block = block.filter(block['data_0'].is_not_null())
    get_trial_metrics(block, metadata, savepath)



if __name__=='__main__':

    path_data = Path(r'../online_data')

    td23 = [f'td23_{i}' for i in [7, 8, 11, 12, 13]]
    td197 = [f'td197_{i}' for i in range(14)]
    td198 = [f'td198_{i}' for i in range(14)]
    td548 = [f'td548_{i}' for i in np.arange(1, 10)]

    control_1 = [f'control_1_{i}' for i in range(100)]
    control_2 = [f'control_2_{i}' for i in range(100)]
    control_3 = [f'control_3_{i}' for i in range(100)]

    to_include = td23 + td197 + td198 + td548 + control_1 + control_2 + control_3

    for session_name, block_num, block in loading.load_each_block(path_data, to_include):
        main(block, block.metadata)

