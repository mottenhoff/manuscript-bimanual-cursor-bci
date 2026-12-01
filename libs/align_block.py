from bisect import bisect_right, bisect_left

import numpy as np
import polars as pl

def locate_trailing_position_in_array(array, value_to_insert):
    '''
    finds where to insert <value_to_insert> in array to 
    maintain order.

    array: np.array (n_samples,)
    value_to_insert: numerical
    '''
    n_samples = array.size
        
    position = bisect_right(array, value_to_insert)

    if position == 0:
        return 0

    if position == n_samples:
        return position - 1
    
    if array[position] > value_to_insert:
        return position - 1
    
    return position

def locate_closest_position_in_array(array, value_to_insert):

    n_samples = array.size

    position = bisect_left(array, value_to_insert)

    if position == 0:
        return 0
    
    if position == n_samples:
        return n_samples - 1
    
    before, after = array[position-1], array[position]
    if after - value_to_insert > value_to_insert - before:
        return position - 1

    return position

def get_insertion_series(arr, array_to_insert, func):
    insertion_array = [func(arr, value) for value in array_to_insert] 
    return np.array(insertion_array, dtype=np.uint32)

def align_by_timestamp(block, method='closest'):
    funcs = {
        'trailing': locate_trailing_position_in_array,
        'closest': locate_closest_position_in_array
    }
    insert_func = funcs[method]

    df = block.binned_features_20ms.with_row_index('index')
    timestamps = 'redis_timestamps_0'
    
    binned_features_timestamps = df[timestamps].to_numpy()
    kalman_timestamps = block.kalman[timestamps].to_numpy()
    game_timestamps = block.game[timestamps].to_numpy()

    kalman_into_binned_features = get_insertion_series(binned_features_timestamps, 
                                                     kalman_timestamps,
                                                     insert_func)
    game_into_binned_features = get_insertion_series(binned_features_timestamps, 
                                                     game_timestamps,
                                                     insert_func)

    kalman = block.kalman.with_columns(index=kalman_into_binned_features)
    game = block.game.with_columns(index=game_into_binned_features)
    
    df = df.join(kalman, on='index', how='left', suffix='_kalman')
    df = df.join(game, on='index', how='left', suffix='_game')
    
    # Game runs on higher framerate, so we remove duplicate rows and keep the first row per duplicate
    df = df.unique(subset=['index'], keep='first', maintain_order=True)

    return df

def align(block):
    df = align_by_timestamp(block)

    is_not_null = is_not_null = df.select(pl.col('redis_timestamps_0_game').is_not_null().arg_true())

    df = df[is_not_null[0].item():is_not_null[-1].item()]
    df = df.select(pl.all().forward_fill())

    return df
