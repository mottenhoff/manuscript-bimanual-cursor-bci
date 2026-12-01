from pathlib import Path
import pickle

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.model_selection import StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn import metrics

from libs.load_sweep import load_blocks
from libs.maps import t18_electrode_mapping as t18
from libs.maps import sweep_labels as labels
from libs.maps import colors

mpl.rc_file('libs/matplotlibrc')

LEFT_LEFT, LEFT_RIGHT, RIGHT_LEFT, RIGHT_RIGHT = np.arange(4)
LEFT, RIGHT = 0, 1

def color_cue(cue, by='default'):

    if by == 'left hand':
        if cue in labels.left_hand_left_all:
            return mpl.cm.Blues(0.3), 'left'
        if cue in labels.left_hand_up_all:
            return mpl.cm.Blues(0.5), 'up'
        if cue in labels.left_hand_right_all:
            return mpl.cm.Blues(0.7), 'right'
        if cue in labels.left_hand_down_all:
            return mpl.cm.Blues(0.9), 'down'
        return 'black', 'no dir'  # no move

    if by == 'right hand':
        if cue in labels.right_hand_left_all:
            return mpl.cm.Reds(0.3), 'left'
        if cue in labels.right_hand_up_all:
            return mpl.cm.Reds(0.5), 'up'
        if cue in labels.right_hand_right_all:
            return mpl.cm.Reds(0.7), 'right'
        if cue in labels.right_hand_down_all:
            return mpl.cm.Reds(0.9), 'down'
        return 'black', 'no dir'  # no move
    
    # fallback
    if cue in labels.unimanual_right_hand:
        return 'red', 'right'
    elif cue in labels.unimanual_left_hand:
        return 'blue', 'left'
    elif cue in labels.no_move:
        return 'black', 'no move'
    else:
        return 'purple', 'both'


def linestyle_cue(cue, by='default'):
    
    if by == 'effector':
        if cue in labels.unimanual_left_hand:
            return '-.', 'ul'
        if cue in labels.unimanual_right_hand:
            return '--', 'ur'
        if cue in labels.bimanual_left_hand:
            return 'solid', 'bim'
        if cue in labels.no_move:
            return ':', 'no eff'

    return 'solid', ''

def plot_phase_individual_neurons(ax, trials, cues, idx_electrode, start_ms, offset_ms, binsize_ms, plot_CI=False, format_by='default'):
    unique_classes = np.unique(cues)
    for class_ in unique_classes:
        cue_idc = np.where(cues==class_)

        class_trial = trials[cue_idc, :, idx_electrode].squeeze()
        mean_trial = class_trial.mean(axis=0)

        _, CI = bootstrap_CI(class_trial, n_repetitions=1000)

        color, label_color = color_cue(class_, format_by)
        linestyle, label_line = linestyle_cue(class_, 'default')
        label = f'{label_color} - {label_line}'

        t = np.arange(mean_trial.size) + (start_ms + offset_ms) / binsize_ms

        ax.plot(t, mean_trial, color=color, linestyle=linestyle, linewidth=2.5, label=label)

        if plot_CI:
            ax.fill_between(t, CI[0, :], CI[1, :], alpha=0.2, color=color)

    return ax

def plot_individual_neurons(trials_cue: npt.NDArray, 
                            trials_go: npt.NDArray,
                            cues: npt.NDArray,
                            savepath: Path,
                            go_start_ms: int,
                            go_start_offset_ms: int,
                            plot_CI: bool=True,
                            format_by: str='default'):

    path = savepath/'single_electrodes'
    path.mkdir(exist_ok=True, parents=True)

    plotted_legend=False
    for elec_name, electrodes in t18.arrays.items():
        for idx_electrode in electrodes:

            fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
            ax = plot_phase_individual_neurons(ax, trials_cue, cues, idx_electrode, 0, 0, 10, plot_CI=plot_CI, format_by=format_by)
            ax = plot_phase_individual_neurons(ax, trials_go, cues, idx_electrode, go_start_ms, go_start_offset_ms, 10, plot_CI=plot_CI, format_by=format_by)

            ax.axvline(0-5, linestyle='--', linewidth=3, color='black')
            ax.axvline(180-5, linestyle='--', linewidth=3, color='black')

            ax.set_xticks(     np.array([0,  50,  100,  140, 180, 230,  280,  330]) - 5)  # Offset by n_smoothing_bins
            ax.set_xticklabels([0, 500, 1000, 1400,   0, 500, 1000, 1500])

            ax.set_title(f'{elec_name} - {idx_electrode}', fontsize='xx-large')
            ax.set_ylabel('Firing rates (SD)', fontsize='xx-large')
            ax.set_xlabel('Time (ms)', fontsize='xx-large')
            ax.tick_params('both', labelsize='x-large')
            ax.spines[['top', 'right']].set_visible(False)

            if not plotted_legend:
                handles, labels = ax.get_legend_handles_labels()
                unique_labels = dict(zip(labels, handles))

                fig_legend, _ = plt.subplots()
                fig_legend.legend(unique_labels.values(), unique_labels.keys(), frameon=False)
                fig_legend.savefig(savepath/'legend.svg')
                plotted_legend = True

            fig.savefig(path/f'{idx_electrode}_{elec_name}.svg')
            plt.close('all')

def plot_single_features(results, group, chance_level, savepath, name):

    # Invalid electrode (i.e. low activity) are labeled with -1. No need
    # to remove explicitely, they are already excluded by methods

    n_sig_per_array = [np.sum(results[array] > chance_level) for array in t18.arrays.values()]

    names = list(group.keys()) 
    n_classes = len(names)

    # individual neurons
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title(' vs. '.join(names) + ' ' + '-'.join(map(str, n_sig_per_array)))
    for array_name, electrodes in t18.arrays.items():
        ax.bar(electrodes, results[electrodes], label=array_name, color=colors.arrays[array_name])
    ax.axhline(chance_level, color='black', linestyle='--', label='Chance level (n=1000)')
    ax.legend(loc='upper left', frameon=False)
    ax.set_xticks(np.arange(0, t18.N_ELECTRODES+1, t18.N_ELECTRODES_PER_ARRAY))
    ax.set_xlabel('Feature', fontsize='xx-large')
    ax.set_ylabel('Balanced accuracy (%)', fontsize='xx-large')
    ax.tick_params('both', labelsize='xx-large')
    ax.set_xlim(-1, len(results))
    ax.set_ylim(0, 1)
    fig.tight_layout()

    fig.savefig(savepath/f'{name}_lda_{"_".join(names)}.svg')

    return fig, ax

def plot_single_features_grouped_per_array(results, group, chance_level, savepath, name):

    names = list(group.keys()) 
    n_classes = len(names)
    data = []
    array_names = []
    for array_name, electrodes in t18.arrays.items():
        result = results[electrodes]
        result = result[result > 0]  # Remove invalid electrodes
        data.append(result)
        array_names.append(array_name)

    positions = np.arange(len(data))

    print(names)
    for i, array in enumerate(data):
        print(f'{array_names[i]}: {np.sum(array > chance_level)} / {len(array)} | {np.sum(array > chance_level) / len(array):.2f}')

    # Violin grouped per array:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title(' vs '.join(names))

    jitter_amount = 0.04
    for array_name, position, array_data in zip(t18.arrays.keys(), positions, data):
        is_invalid = array_data < 0
        array_data = array_data[~is_invalid]
        # Add jitter to x-coordinates
        x_jittered = np.random.normal(position, jitter_amount, size=len(array_data))
        ax.scatter(x_jittered, array_data, alpha=0.4, s=20, edgecolor='black', color=colors.arrays[array_name], zorder=3)


    violins = ax.violinplot(data, np.arange(len(data)), showmeans=True, showextrema=False)

    for array_name, violin in zip(t18.arrays.keys(), violins['bodies']):
        violin.set_facecolor(colors.arrays[array_name])
        violin.set_alpha(0.7)

    violins['cmeans'].set_edgecolor('black')
    violins['cmeans'].set_linewidth(2)
    violins['cmeans'].set_zorder(4)
    violins['cmeans'].set_label('mean')

    ax.axhline(chance_level, color='black', linestyle='--', label='chance level (n=1000)')
    ax.set_xticks(positions)
    ax.set_xticklabels(t18.arrays.keys(), fontsize='xx-large')
    ax.set_ylabel('Balanced accuracy (%)', fontsize='xx-large')
    ax.tick_params('y', labelsize='xx-large')
    ax.set_ylim(0.10, 0.70)
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout()


    fig.savefig(savepath/f'{name}_lda_{"_".join(names)}.svg')


    # permutations to ask the question: Given these chance levels, what is the
    # the probability of observing this distribution of signficant channels across
    # arrays?
    obs = np.var([np.sum(d > chance_level) for d in data])
    flattened_chance_levels = np.hstack(data) > chance_level
    n_per_array = [d.size for d in data]

    hits = []
    reps = 10#0_000
    slices = np.cumsum([0] + n_per_array)
    for _ in range(reps):
        shuffled = np.random.permutation(flattened_chance_levels)
        per_arr = [shuffled[s:e].sum() for s, e in zip(slices[:-1], slices[1:])]
        hits.append(np.var(per_arr))
    hits = np.sum(np.array(hits) >= obs)
    p = (hits + 1) / (reps + 1)
    print(f'chance of observing this observation in {reps} samples: {p}')

    return fig, ax

def get_condition_cues(cues, group):
    # not included = -1 and ''

    new_cues = np.zeros(cues.size) - 1
    new_names = np.full(new_cues.size, '').astype('<U16')
    for i, (group_name, set_) in enumerate(group.items()):
        is_set = np.where(np.isin(cues, set_))
        new_cues[is_set] = i
        new_names[is_set] = group_name
    is_in_set = new_cues >= 0

    return new_cues[is_in_set], new_names[is_in_set], is_in_set

def cross_validate(x, y, folds):
    # folds = list[list[int]]] or generator

    y_hat = np.zeros(y.shape)
    scores = []
    for train_idc, test_idc in folds:

        train_x, train_y = x[train_idc], y[train_idc]
        test_x,  test_y =  x[test_idc],  y[test_idc]

        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0)
        train_x = (train_x - mean) / (std + 1e-8)
        test_x = (test_x - mean) / (std + 1e-8)

        clf = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        clf.fit(train_x, train_y)
        yh = clf.predict(test_x)

        y_hat[test_idc] = yh
        scores.append(metrics.balanced_accuracy_score(test_y, yh))

    return y_hat, scores

def permute_chance_levels(x, y, n_folds=5, n_repetitions=1000, alpha=0.05):

    scores = []
    for _ in np.arange(n_repetitions):

        shuffled_y = np.random.permutation(y)
        folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True).split(x, shuffled_y))

        y_hat, _ = cross_validate(x, shuffled_y, folds)

        score =  metrics.balanced_accuracy_score(y, y_hat)
        scores.append(score)
        
    scores = np.sort(scores)

    chance_level_idx = int((1-alpha) * n_repetitions)
    return scores[chance_level_idx]

def bootstrap_CI(arr: npt.NDArray, n_repetitions=1000, confidence_interval=0.95):
    # Samples from data with replacement
    n_samples, _ = arr.shape
    means = []
    for _ in np.arange(n_repetitions):
        idc = np.random.randint(0, n_samples, n_samples)
        means.append(arr[idc].mean(axis=0))

    means = np.vstack(means)

    alpha = 1 - confidence_interval
    lower_percentile = alpha / 2 * 100
    upper_percentile = (1 - (alpha / 2)) * 100

    CI = np.percentile(means, [lower_percentile, upper_percentile], axis=0)

    return means, CI

def decode_per_feature(groups, n_folds, trials, cues, savepath, run_decoding=True, calculate_chance_levels=False, chance_n_repetitions=1000, remove_contralateral=False):

    (savepath/'data').mkdir(exist_ok=True, parents=True)

    n_trials, n_bins, n_features = trials.shape

    for i, group in enumerate(groups):

        group_id = '_'.join(f'{k}' for k in group)

        # Extract trials
        condition_cues, condition_names, is_in_set = get_condition_cues(cues, group)
        selected_trials = trials[is_in_set]
        selected_cues = cues[is_in_set]

        if run_decoding:

            folds = list(StratifiedKFold(n_folds, shuffle=True).split(np.arange(selected_trials.shape[0]), condition_cues))

            y_hats = []
            decoding_scores = []
            for i, neuron in enumerate(selected_trials.transpose(2, 0, 1)):

                # Low-variance electrodes are kept as -1 so scores stay aligned with t18.arrays indices
                if np.var(neuron) < 0.1:
                    decoding_scores.append(-1)
                    continue

                y_hat, cv_score = cross_validate(neuron, condition_cues, folds)
                decoding_scores.append(metrics.balanced_accuracy_score(condition_cues, y_hat))
                y_hats.append(y_hat)
            decoding_scores = np.array(decoding_scores)

            np.save(savepath/'data'/f'decoding_scores_{group_id}.npy', decoding_scores)

        else:
            decoding_scores = np.load(savepath/'data'/f'decoding_scores_{group_id}.npy')

        if calculate_chance_levels:

            chance_levels = []
            for neuron in selected_trials.transpose(2, 0, 1):
                if np.var(neuron) < 0.1:
                    continue
                chance_levels.append(permute_chance_levels(neuron, condition_cues, n_folds, chance_n_repetitions))

            with open(savepath/'data'/f'chance_levels_single_feature_{group_id}.pkl', 'wb') as f:
                pickle.dump(chance_levels, f)
            chance_level = max(chance_levels)

        else:
            try:
                chance_level = max(np.load(savepath/'data'/f'chance_levels_single_feature_{group_id}.pkl', allow_pickle=True))
            except Exception as e:
                print(f'failed to load chance levels for {group_id}, using base chance level')
                chance_level = 1/(len(group.keys()))

        fig, ax = plot_single_features(decoding_scores, group, chance_level, savepath, 'single_features')
        fig, ax = plot_single_features_grouped_per_array(decoding_scores, group, chance_level, savepath, 'single_features_grouped')

    return


def main(filepaths: list[Path]):
    savepath = Path('./figure_output/single_electrode_decoding')
    savepath.mkdir(exist_ok=True, parents=True)

    groups = [
        # Effector
       {'no move': labels.no_move,
        'unimanual lefthand': labels.unimanual_left_hand, 
        'unimanual righthand': labels.unimanual_right_hand,
        'bimanual': labels.bimanual_left_hand},  # This group is very skewed.

        # left hand direction
       {'no move': labels.no_move,
        'left hand left': labels.left_hand_left_all,
        'left hand up': labels.left_hand_up_all,
        'left hand right': labels.left_hand_right_all,
        'left hand down': labels.left_hand_down_all},

        # right hand direction
       {'no move': labels.no_move,
        'right hand left':  labels.right_hand_left_all,
        'right hand up':    labels.right_hand_up_all,
        'right hand right': labels.right_hand_right_all,
        'right hand down':  labels.right_hand_down_all},
    ]

    plot_individual_neuron_mean_response = True
    run_decoding = True
    calculate_chance_levels = True
    n_repetitions = 1000
    n_folds = 5

    savepath_single_elec = savepath/'single_electrodes'
    savepath_single_elec.mkdir(exist_ok=True, parents=True)
    trials_cue, trials_go, cues = load_blocks(filepaths,
                                              electrodes_to_remove=[],
                                              electrodes_to_zero=[],
                                              compression_factor=1,
                                              smooth_width_ms=100,
                                              go_start_offset_ms=0,
                                              go_end_offset_ms=0
                                              )
    if plot_individual_neuron_mean_response:
        go_start_ms = 1800
        go_start_offset_ms = -200
        plot_individual_neurons(trials_cue, 
                                trials_go,
                                cues,
                                savepath_single_elec,
                                go_start_ms,
                                go_start_offset_ms,
                                plot_CI=False,
                                format_by='default')

    start, stop = [20, 120]
    trials_go = trials_go[:, start:stop, :t18.N_ELECTRODES]
    decode_per_feature(groups,
                       n_folds, 
                       trials_go,
                       cues,
                       savepath,
                       run_decoding=run_decoding,
                       calculate_chance_levels=calculate_chance_levels,
                       chance_n_repetitions=n_repetitions, 
                       remove_contralateral=False)

    return

if __name__=='__main__':
    filepaths = sorted(list(Path('../online_data/instructed_delay_task/rdb_to_mat').glob('*block*.mat')))
    main(filepaths)

