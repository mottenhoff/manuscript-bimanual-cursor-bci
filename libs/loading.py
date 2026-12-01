import json
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

from scipy.io import loadmat
import numpy as np
import polars as pl

@dataclass
class BlockFiles:
    kalman: tuple
    game: tuple
    binned_features_10ms: tuple
    binned_features_20ms: tuple
    metadata: dict

@dataclass
class Block:
    kalman: pl.DataFrame
    game: pl.DataFrame
    binned_features_10ms: pl.DataFrame
    binned_features_20ms: pl.DataFrame
    metadata: dict

def get_all_session_files(data_folder: Path) -> dict:
    all_block_folders = list(data_folder.glob('*/*_block_*'))

    session_files = defaultdict(dict)
    for block_path in all_block_folders:
        if not block_path.is_dir():
            continue

        # Session (e.g. td23, control_1) is the parent folder; metadata.txt is not used because it contains dates.
        session_name = block_path.parent.name
        block_num = int(block_path.name.split('_')[-1])

        binnedFeatures_10ms = block_path/f'binnedFeatures_10ms.mat'

        filepath_kalman = list(block_path.glob('*kalman*'))[0]

        block_files = BlockFiles(
            block_path/filepath_kalman.name,
            block_path/f'game_bimanual_cursor_output.mat',
            binnedFeatures_10ms if binnedFeatures_10ms.exists() else None,
            block_path/f'binnedFeatures.mat',
            {'session_name': session_name, 'block_num': block_num})

        session_files[session_name][block_num] = block_files
    
    return session_files

def load_each_block(data_folder: Path, include=[]):
    '''Iterator that returns each block loaded'''
    session_files = get_all_session_files(data_folder)

    for session_name, blocks in session_files.items():
        for block_num, block in blocks.items():
            
            if include and f'{session_name}_{block_num}' not in include:
                continue

            block = load_block(block)

            yield session_name, block_num, block

def format_stream(data: dict) -> pl.DataFrame:
    # turn into dataframes
    dfs = []
    for key, values in data.items():

        if values.ndim == 1:
            values = values[np.newaxis, :]

        _, n_columns = values.shape
        df = pl.from_numpy(values,
                           schema=[f'{key}_{col_num}' for col_num in range(n_columns)])
        dfs.append(df)

    df = pl.concat(dfs, how='horizontal')
    return df

def load_stream(filepath: Path) -> pl.DataFrame:
    # loads the files, get the types per column, cast
    # into polars DataFrame
    data = loadmat(filepath)
    del data['__header__']
    del data['__version__']
    del data['__globals__']

    df = format_stream(data)
    
    # Rename some misspelled columns
    df = df.rename({
        'right_target_positon_0': 'right_target_position_0',
        'right_target_positon_1': 'right_target_position_1',
        'timestamps_0': 'redis_timestamps_0'},
        strict=False)

    return df

def load_block(block_files: BlockFiles):

    block = Block(
        load_stream(block_files.kalman) if block_files.kalman else None,
        load_stream(block_files.game) if block_files.game else None,
        load_stream(block_files.binned_features_10ms) if block_files.binned_features_10ms else None,
        load_stream(block_files.binned_features_20ms) if block_files.binned_features_20ms else None,
        block_files.metadata
    )

    return block

def load_block_metrics_from_json(session_ids: list[str], path_data: Path):
    data = {}
    for session_id in session_ids:
        # rsplit because session names like control_1 contain underscores
        session, block_num = session_id.rsplit('_', 1)
        session_name = f'{session}_block_{block_num}'
        path_metrics = path_data/session_name/'metrics.json'
        if not path_metrics.exists():
            print(f'{str(path_metrics)} does not exists.')
            continue

        with open(path_metrics, 'r') as f:
            data[session_id] = json.load(f)

    return data
