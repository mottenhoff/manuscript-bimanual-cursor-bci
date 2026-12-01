from pathlib import Path

def get_savepath_from_metadata(metadata, parent=Path('./figure_output/individual_blocks')):
    parent = Path(parent)
    
    path = parent/f'{metadata['session_name']}_block_{metadata['block_num']}'
    path.mkdir(exist_ok=True, parents=True)

    return path

