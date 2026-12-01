individual_cues = [ '⇦', '⇧', '⇨', '⇩', '⨯']

arrow_to_letter = {
    '⇦\t⇦': 'L-L',
    '⇦\t⇧': 'L-U',
    '⇦\t⇨': 'L-R',
    '⇦\t⇩': 'L-D',
    '⇦\t⨯': 'L-X',
    '⇧\t⇦': 'U-L',
    '⇧\t⇧': 'U-U',
    '⇧\t⇨': 'U-R',
    '⇧\t⇩': 'U-D',
    '⇧\t⨯': 'U-X',
    '⇨\t⇦': 'R-L',
    '⇨\t⇧': 'R-U',
    '⇨\t⇨': 'R-R',
    '⇨\t⇩': 'R-D',
    '⇨\t⨯': 'R-X',
    '⇩\t⇦': 'D-L',
    '⇩\t⇧': 'D-U',
    '⇩\t⇨': 'D-R',
    '⇩\t⇩': 'D-D',
    '⇩\t⨯': 'D-X',
    '⨯\t⇦': 'X-L',
    '⨯\t⇧': 'X-U',
    '⨯\t⇨': 'X-R',
    '⨯\t⇩': 'X-D',
    '⨯\t⨯': 'X-X',
}

no_move = ['⨯\t⨯']

unimanual_left = [
    '⇦\t⨯',
    '⨯\t⇦',
]

unimanual_up = [
    '⨯\t⇧',
    '⇧\t⨯',
]

unimanual_right = [
    '⨯\t⇨',
    '⇨\t⨯',
]

unimanual_down = [
    '⨯\t⇩',
    '⇩\t⨯',
]

unimanual_left_hand = [
    '⇦\t⨯',
    '⇧\t⨯',
    '⇨\t⨯',
    '⇩\t⨯',
]

unimanual_left_hand_up = [
    '⇧\t⨯',
]

unimanual_left_hand_right = [
    '⇨\t⨯',
]

unimanual_left_hand_down = [
    '⇩\t⨯',
]

unimanual_left_hand_left = [
    '⇦\t⨯',
]

unimanual_right_hand = [
    '⨯\t⇦',
    '⨯\t⇧',
    '⨯\t⇨',
    '⨯\t⇩',
]

unimanual_right_hand_up = [
    '⨯\t⇧',
]

unimanual_right_hand_right = [
    '⨯\t⇨',
]

unimanual_right_hand_down = [
    '⨯\t⇩',
]

unimanual_right_hand_left = [
    '⨯\t⇦',
]

unimanual = [
    '⇦\t⨯',
    '⇧\t⨯',
    '⇨\t⨯',
    '⇩\t⨯',
    '⨯\t⇦',
    '⨯\t⇧',
    '⨯\t⇨',
    '⨯\t⇩',
]

bimanual_left_hand = [
    '⇦\t⇦',
    '⇦\t⇧',    
    '⇦\t⇨',
    '⇦\t⇩',
    '⇧\t⇦',
    '⇧\t⇧',
    '⇧\t⇨',
    '⇧\t⇩',
    '⇨\t⇦',
    '⇨\t⇧',
    '⇨\t⇨',
    '⇨\t⇩',
    '⇩\t⇦',
    '⇩\t⇧',
    '⇩\t⇨',
    '⇩\t⇩',
]

bimanual_right_hand = [
    '⇦\t⇦',
    '⇧\t⇦',
    '⇨\t⇦',
    '⇩\t⇦',
    '⇦\t⇧',    
    '⇧\t⇧',
    '⇨\t⇧',
    '⇩\t⇧',
    '⇦\t⇨',
    '⇧\t⇨',
    '⇨\t⇨',
    '⇩\t⇨',
    '⇦\t⇩',
    '⇧\t⇩',
    '⇨\t⇩',
    '⇩\t⇩',
]

bimanual_horizontal = [
    '⇦\t⇦',
    '⇦\t⇨',
    '⇨\t⇦',
    '⇨\t⇨',
]

bimanual_vertical = [
    '⇧\t⇧',
    '⇧\t⇩',
    '⇩\t⇧',
    '⇩\t⇩',
]

bimanual_perpendicular = [
    '⇧\t⇦',
    '⇩\t⇦',
    '⇦\t⇧',    
    '⇨\t⇧',
    '⇧\t⇨',
    '⇩\t⇨',
    '⇦\t⇩',
    '⇨\t⇩',
]

bimanual_inphase = [
    '⇧\t⇧',
    '⇩\t⇩',
    '⇦\t⇨',
    '⇨\t⇦',
]

bimanual_antiphase = [
    '⇧\t⇩',
    '⇩\t⇧',
    '⇦\t⇦',
    '⇨\t⇨',
]


bimanual_congruent = [ # Technically antiphase
    '⇧\t⇧',
    '⇩\t⇩',
    '⇦\t⇦',
    '⇨\t⇨',
]

bimanual_opposite = [
    '⇦\t⇨',
    '⇨\t⇦',
    '⇧\t⇩',
    '⇩\t⇧',
]

left_hand_left_all = [
    '⇦\t⇦',
    '⇦\t⇧',
    '⇦\t⇨',
    '⇦\t⇩',
    '⇦\t⨯'
]

left_hand_up_all = [
    '⇧\t⇦',
    '⇧\t⇧',
    '⇧\t⇨',
    '⇧\t⇩',
    '⇧\t⨯'
]

left_hand_right_all = [
    '⇨\t⇦',
    '⇨\t⇧',
    '⇨\t⇨',
    '⇨\t⇩',
    '⇨\t⨯'
]

left_hand_down_all = [
    '⇩\t⇦',
    '⇩\t⇧',
    '⇩\t⇨',
    '⇩\t⇩',
    '⇩\t⨯'
]

left_hand_left_bimanual = [
    '⇦\t⇦',
    '⇦\t⇧',
    '⇦\t⇨',
    '⇦\t⇩',
]

left_hand_up_bimanual = [
    '⇧\t⇦',
    '⇧\t⇧',
    '⇧\t⇨',
    '⇧\t⇩',
]

left_hand_right_bimanual = [
    '⇨\t⇦',
    '⇨\t⇧',
    '⇨\t⇨',
    '⇨\t⇩',
]

left_hand_down_bimanual = [
    '⇩\t⇦',
    '⇩\t⇧',
    '⇩\t⇨',
    '⇩\t⇩',
]

right_hand_left_all = [
    '⇦\t⇦',
    '⇧\t⇦',
    '⇨\t⇦',
    '⇩\t⇦',
    '⨯\t⇦',
]


right_hand_up_all = [
    '⇦\t⇧',
    '⇧\t⇧',
    '⇨\t⇧',
    '⇩\t⇧',
    '⨯\t⇧',
]


right_hand_right_all = [
    '⇦\t⇨',
    '⇧\t⇨',
    '⇨\t⇨',
    '⇩\t⇨',
    '⨯\t⇨',
]


right_hand_down_all = [
    '⇦\t⇩',
    '⇧\t⇩',
    '⇨\t⇩',
    '⇩\t⇩',
    '⨯\t⇩',
]

right_hand_left_bimanual = [
    '⇦\t⇦',
    '⇧\t⇦',
    '⇨\t⇦',
    '⇩\t⇦',
]


right_hand_up_bimanual = [
    '⇦\t⇧',
    '⇧\t⇧',
    '⇨\t⇧',
    '⇩\t⇧',
]


right_hand_right_bimanual = [
    '⇦\t⇨',
    '⇧\t⇨',
    '⇨\t⇨',
    '⇩\t⇨',
]


right_hand_down_bimanual = [
    '⇦\t⇩',
    '⇧\t⇩',
    '⇨\t⇩',
    '⇩\t⇩',
]

unimanual_left_right = [
    '⇨\t⨯',
    '⇦\t⨯',
    '⨯\t⇦',
    '⨯\t⇨',
]

bimanual_left_right = [
    '⇦\t⇦',
    '⇦\t⇨',
    '⇨\t⇦',
    '⇨\t⇨',
]

unimanual_up_down = [
    '⇧\t⨯',
    '⇩\t⨯',
    '⨯\t⇧',
    '⨯\t⇩',
]

bimanual_up_down = [
    '⇧\t⇧',
    '⇧\t⇩',
    '⇩\t⇧',
    '⇩\t⇩',
]

left_hand_involvement = [
    '⇦\t⇦',
    '⇦\t⇧',    
    '⇦\t⇨',
    '⇦\t⇩',
    '⇧\t⇦',
    '⇧\t⇧',
    '⇧\t⇨',
    '⇧\t⇩',
    '⇨\t⇦',
    '⇨\t⇧',
    '⇨\t⇨',
    '⇨\t⇩',
    '⇩\t⇦',
    '⇩\t⇧',
    '⇩\t⇨',
    '⇩\t⇩',
    '⇦\t⨯',
    '⇧\t⨯',
    '⇨\t⨯',
    '⇩\t⨯',
]

right_hand_involvement = [
    '⇦\t⇦',
    '⇦\t⇧',    
    '⇦\t⇨',
    '⇦\t⇩',
    '⇧\t⇦',
    '⇧\t⇧',
    '⇧\t⇨',
    '⇧\t⇩',
    '⇨\t⇦',
    '⇨\t⇧',
    '⇨\t⇨',
    '⇨\t⇩',
    '⇩\t⇦',
    '⇩\t⇧',
    '⇩\t⇨',
    '⇩\t⇩',
    '⨯\t⇦',
    '⨯\t⇧',
    '⨯\t⇨',
    '⨯\t⇩',
]
