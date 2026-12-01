import cmcrameri as cmc  # type: ignore[attr-defined] 

from libs.maps import sweep_labels as labels

black = (0.0, 0.0, 0.0, 1.0)
white = (1.0, 1.0, 1.0, 1.0)

cmap = getattr(cmc.cm, 'roma_r')
left = cmap(0.0)
right = cmap(1.0)
no_move = black

cursor_left_norm = left
cursor_right_norm = right
cursor_both_norm = (0.498, 0.282, 0.447, 1.0)

arrays = {'v6d':  cmap(0.0),
          'mv6d': cmap(0.1), 
          'md6d': cmap(0.2),
          'd6d':  cmap(0.3),
          'rl6d': cmap(0.9),
          'rm6d': cmap(1.0)}

hemisphere = {'left': left,
              'right': right}

cmap = getattr(cmc.cm, 'batlow')
clusters = [
    cmap(0.1),
    cmap(0.5),
    cmap(0.7)
]

def color_by_right_hand_direction(cue):
    cmap = cmc.cm.bilbao
    
    if cue in labels.right_hand_up_all:
        return cmap(0)

    if cue in labels.right_hand_right_all:
        return cmap(0.2)

    if cue in labels.right_hand_down_all:
        return cmap(0.4)

    if cue in labels.right_hand_left_all:
        return cmap(0.6)

    if cue in labels.unimanual_left_hand:
        return cmc.cm.lapaz(0)
    
    if cue in labels.no_move:
        return black

    raise ValueError(f'Cue <{cue}> is unknown')
    
def color_by_left_hand_direction(cue):
    cmap = cmc.cm.lapaz
    
    if cue in labels.left_hand_up_all:
        return cmap(0)

    if cue in labels.left_hand_right_all:
        return cmap(0.2)

    if cue in labels.left_hand_down_all:
        return cmap(0.4)

    if cue in labels.left_hand_left_all:
        return cmap(0.6)

    if cue in labels.unimanual_right_hand:
        return cmc.cm.bilbao(0)
    
    if cue in labels.no_move:
        return black

    raise ValueError(f'Cue <{cue}> is unknown')
