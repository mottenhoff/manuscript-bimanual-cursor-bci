import numpy as np
import numpy.typing as npt

import matplotlib.pyplot as plt

def _movmean(x: npt.NDArray,
             win_steps: int,
             ) -> npt.NDArray:
    kernel = np.ones(win_steps) / win_steps
    return np.convolve(x, kernel, mode='same')

def orthogonal_direction_changes(cursor_pos: npt.NDArray, 
                                 target_pos: npt.NDArray,
                                 smooth_step: int=0,
                                 plot=False) -> npt.NDArray:
    '''
    Detects when the cursor was moving towards the target at the previous
    data point, but is moving away from the target at the current data
    point.

    Removal of dwell time and other special cases should be handled
    outside of this function.

    params:
        cursor_pos: [n_samples, 2] float
            x, y position of cursor per timestep

        target_pos = [n_samples, 2] or [1, 2] float
            x, y position of target

        smooth_step = int
            number of steps to take moving mean over. This will
            remove all micro orthogonal changes and only leave
            macro orthogonal changes.

    returns:
        is_orthogonal: [n_samples,] bool
            true if orthogonal change at each timestep
    '''

    n_samples = cursor_pos.shape[0]

    if target_pos.size == 2:
        target_pos = np.tile(np.array(target_pos), [n_samples, 1])

    if smooth_step > 0:
        cursor_pos[:, 0] = _movmean(cursor_pos[:, 0], smooth_step)
        cursor_pos[:, 1] = _movmean(cursor_pos[:, 1], smooth_step)

    goal_vec = target_pos - cursor_pos
    cursor_vel = np.diff(cursor_pos, axis=0, prepend=cursor_pos[[0], :])

    dot_per_step = np.sum(cursor_vel * goal_vec, axis=1)

    # an orthogonal change is when the previous step dot > 0 and the next step dot <=
    is_orthogonal = [True if prev > 0 and curr <= 0 else False for prev, curr in zip(dot_per_step[:-1],
                                                                                     dot_per_step[1:])]
    is_orthogonal = np.concatenate([[False], is_orthogonal])

    if plot:
        fig, ax = plt.subplots(figsize=(10, 10))
        fig.suptitle('Orthogonal direction change')
        ax.text(cursor_pos[0, 0], cursor_pos[0, 1], 'start', color='black')
        for i, dps in enumerate(dot_per_step):
            ax.text(cursor_pos[i, 0]+0.02, cursor_pos[i, 1]+0.02, f'{dps:.2f}')
        ax.plot(cursor_pos[:, 0], cursor_pos[:, 1], '-', color='black', linewidth=0.2)
        ax.scatter(target_pos[0, 0], target_pos[0, 1], color='red', s=20, label='target')
        ax.quiver(cursor_pos[:, 0], cursor_pos[:, 1], 
                  goal_vec[:, 0], goal_vec[:, 1], 
                  color='red', alpha=0.5, label='to target')
        ax.quiver(cursor_pos[:, 0], cursor_pos[:, 1], 
                  cursor_vel[:, 0], cursor_vel[:, 1], 
                  color='blue', alpha=0.5, label='velocity')
        ax.scatter(cursor_pos[:, 0], cursor_pos[:, 1], c=is_orthogonal)
        ax.legend()
        ax.axis('equal')
        plt.show()

    return np.sum(is_orthogonal)

def movement_direction_changes(cursor_pos: npt.NDArray, 
                               target_pos: npt.NDArray,
                               smooth_step: int=0,
                               plot=False) -> npt.NDArray:
    '''
    Detects whether the direction movement direction has changed. True
    if previous step moved towards one side of the target (e.g. to the
    left) and the current step towards the other side of the target
    (e.g. to the right).

    Removal of dwell time and other special cases should be handled
    outside of this function.

    params:
        cursor_pos: [n_samples, 2] float
            x, y position of cursor per timestep

        target_pos = [n_samples, 2] or [1, 2] float
            x, y position of target

        smooth_step = int
            number of steps to take moving mean over. This will
            remove all micro orthogonal changes and only leave
            macro orthogonal changes.

    returns:
        has_changed: [n_samples,] bool
            true if changed direction at timestep
    '''
    n_samples = cursor_pos.shape[0]

    if target_pos.size == 2:
        target_pos = np.tile(np.array(target_pos), [n_samples, 1])

    if smooth_step > 0:
        cursor_pos[:, 0] = _movmean(cursor_pos[:, 0], smooth_step)
        cursor_pos[:, 1] = _movmean(cursor_pos[:, 1], smooth_step)

    goal_vec = target_pos - cursor_pos
    cursor_vel = np.diff(cursor_pos, axis=0, prepend=cursor_pos[[0], :])

    dir_per_step = goal_vec[:, 0] * cursor_vel[:, 1] - goal_vec[:, 1] * cursor_vel[:, 0]
    has_changed = [True if prev*curr < 0 else False for prev, curr in zip(dir_per_step[:-1],
                                                                          dir_per_step[1:])]
    has_changed = np.concatenate([[False], has_changed])

    if plot:
        fig, ax = plt.subplots(figsize=(10, 10))
        fig.suptitle('Movement direction change')
        ax.text(cursor_pos[0, 0], cursor_pos[0, 1], 'start', color='black')
        ax.plot(cursor_pos[:, 0], cursor_pos[:, 1], '-', color='black', linewidth=0.2)
        ax.scatter(target_pos[0, 0], target_pos[0, 1], color='red', s=20, label='target')
        ax.quiver(cursor_pos[:, 0], cursor_pos[:, 1], 
                  goal_vec[:, 0], goal_vec[:, 1], 
                  color='red', alpha=0.5, label='to target')
        ax.quiver(cursor_pos[:, 0], cursor_pos[:, 1], 
                  cursor_vel[:, 0], cursor_vel[:, 1], 
                  color='blue', alpha=0.5, label='velocity')
        ax.scatter(cursor_pos[:, 0], cursor_pos[:, 1], c=has_changed, s=20)
        ax.legend()
        ax.axis('equal')
        plt.show()

    return np.sum(has_changed)

def distance_ratio(cursor_pos: npt.NDArray, 
                   target_pos: npt.NDArray,
                   cursor_radius: npt.NDArray,
                   target_radius: npt.NDArray,
                   smooth_step: int=0,
                   plot=False) -> np.float64:
    '''
    Calculates ratio between optimal path length and
    the actual path length. Perfect = 1, Worst = 0
    
    Only defined for successful trials
  
    params:
        cursor_pos: [n_samples, 2] float
            x, y position of cursor per timestep

        target_pos = [n_samples, 2] or [1, 2] float
            x, y position of target

        smooth_step = int
            not implemented

    returns:
        distance_ratio: np.float64
    '''

    start_pos = cursor_pos[0, :]
    optimal_path = np.linalg.norm(target_pos - start_pos - target_radius - cursor_radius)

    step_distance = np.linalg.norm(np.diff(cursor_pos, axis=0), axis=1)
    actual_path = np.sum(step_distance)

    dr = optimal_path / actual_path

    return dr

def movement_error(cursor_pos: npt.NDArray, 
                   target_pos: npt.NDArray,
                   smooth_step: int=0,
                   plot=False) -> np.float64:
    '''
    Calculates the mean absolute distance to the optimal trajectory.
    perfect = 0

    Removal of dwell time and other special cases should be handled
    outside of this function.

    params:
        cursor_pos: [n_samples, 2] float
            x, y position of cursor per timestep

        target_pos = [n_samples, 2] or [1, 2] float
            x, y position of target

        smooth_step = int
            number of steps to take moving mean over. This will
            remove all micro orthogonal changes and only leave
            macro orthogonal changes.

    returns:
        movement_error: float
    '''

    n_samples = cursor_pos.shape[0]

    if target_pos.size > 2:
        target_pos = target_pos[0, :]

    if smooth_step > 0:
        cursor_pos[:, 0] = _movmean(cursor_pos[:, 0], smooth_step)
        cursor_pos[:, 1] = _movmean(cursor_pos[:, 1], smooth_step)

    start_pos = cursor_pos[0, :]

    goal_axis = target_pos - start_pos
    goal_axis_length = np.linalg.norm(goal_axis)
    goal_axis_norm = goal_axis / goal_axis_length
    
    pos_from_start = cursor_pos - start_pos

    # calculate perpendicular distance
    perpendicular_distance = np.abs(np.cross(pos_from_start, goal_axis_norm))
    movement_error = np.mean(perpendicular_distance[1:])  # Exclude first sample, because d=0 by definition

    if plot:
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.plot([start_pos[0], target_pos[0]], [start_pos[1], target_pos[1]], 
                'r--', linewidth=2, label='ideal path', zorder=2)
        ax.plot(cursor_pos[:, 0], cursor_pos[:, 1], 'k-', 
                linewidth=0.5, label='actual path')

        # Draw perpendicular lines
        for i in range(0, n_samples):
            # Project point onto task axis
            proj_length = np.dot(pos_from_start[i], goal_axis_norm)
            proj_point = start_pos + proj_length * goal_axis_norm
            ax.plot([cursor_pos[i, 0], proj_point[0]], 
                   [cursor_pos[i, 1], proj_point[1]], 
                   'gray', alpha=0.3, linewidth=0.5)
        ax.scatter(cursor_pos[:, 0], cursor_pos[:, 1], 
                            c=perpendicular_distance, cmap='viridis', 
                            s=20, zorder=3)
        for i, dist in enumerate(perpendicular_distance):
            ax.text(cursor_pos[i, 0]+0.02, cursor_pos[i, 1]+0.02, f'{dist:.2f}')
        ax.scatter(start_pos[0], start_pos[1], color='green', 
                  s=100, label='start', zorder=5, edgecolor='black')
        ax.scatter(target_pos[0], target_pos[1], color='red', 
                  s=100, label='target', zorder=5, edgecolor='black')
        ax.set_title(f'Movement Error (ME) = {movement_error:.2f}')
        ax.legend()
        ax.axis('equal')
        plt.show()

    return movement_error

def movement_variability(cursor_pos: npt.NDArray, 
                         target_pos: npt.NDArray,
                         smooth_step: int=0,
                         plot=False) -> np.float64:
    '''
    Calculates the standard deviation of the absolute distance 
    to the optimal trajectory. Perfect = 0. Similar to
    movement_error()

    params:
        cursor_pos: [n_samples, 2] float
            x, y position of cursor per timestep

        target_pos = [n_samples, 2] or [1, 2] float
            x, y position of target

        smooth_step = int
            not implemented

    returns:
        movement_var: np.float64
    '''

    n_samples = cursor_pos.shape[0]

    if target_pos.size > 2:
        target_pos = target_pos[0, :]

    if smooth_step > 0:
        cursor_pos[:, 0] = _movmean(cursor_pos[:, 0], smooth_step)
        cursor_pos[:, 1] = _movmean(cursor_pos[:, 1], smooth_step)

    start_pos = cursor_pos[0, :]

    goal_axis = target_pos - start_pos
    goal_axis_length = np.linalg.norm(goal_axis)
    goal_axis_norm = goal_axis / goal_axis_length
    
    pos_from_start = cursor_pos - start_pos

    # calculate perpendicular distance
    perpendicular_distance = np.abs(np.cross(pos_from_start, goal_axis_norm))
    movement_var = np.std(perpendicular_distance[1:])  # Exclude first sample, because d=0 by definition

    return movement_var

def target_exits_per_hit(is_on_target: npt.NDArray) -> npt.NDArray:
    '''
    Calculates number of times the cursor was on target, but moved off.
    If the cursor never reached the target, 0 is returned. 

    params:
        is_on_target: [n_samples,] bool
            boolean whether the cursor was on target on this timestep

    returns:
        result: int
            number of times the cursor moved off the target.
    '''
    switched = np.diff(is_on_target.astype(int))
    return np.sum(switched == -1)

def get_cursor_metrics(cursor_pos: npt.NDArray,
                       target_pos: npt.NDArray, 
                       cursor_radius: float,
                       target_radius: float,
                       smooth_step: float=0,
                       plot: bool=False) -> dict:
    ''' Calculates multiple cursor metrics as used in Simeral et al. 2011. See individual
    functions for details. Input is expected to be single trial. Its recommended to exclude
    the part where the cursor hits the target for the first time.

    cursor_pos: [n_samples, 2]
        x, y coordinates of cursor movement in a single trial
    target_pos: [2,]
        x, y coordinate of the target position in this trial
    smooth_step:
        smoothing over bins, particularly used for orthogonal_direction_changes to prevent
        noisy movements to be flagged as change in direction. Takes moving mean of width
        in smooth_step samples
    plot:
        provides a plot to show the calculation for most metrics.

    returns:
        dictionary of metrics
        '''

    if target_pos.size != 2:
        raise ValueError('target_pos is expected to be np array of shape (2,)')
    target_pos = target_pos.squeeze()

    args = (cursor_pos, target_pos)
    kwargs = {'smooth_step': smooth_step, 'plot': plot}

    return {'odc': orthogonal_direction_changes(*args, **kwargs),
            'mdc': movement_direction_changes(*args, **kwargs),
            'dr': distance_ratio(*args, cursor_radius, target_radius, **kwargs),
            'me': movement_error(*args, **kwargs),
            'mv': movement_variability(*args, **kwargs),
    }
