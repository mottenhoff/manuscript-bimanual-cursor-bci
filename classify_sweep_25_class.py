from pathlib import Path
from itertools import product
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import balanced_accuracy_score
import cmcrameri.cm as cmc

from libs.load_sweep import load_blocks
from libs.maps import t18_electrode_mapping as t18

mpl.rc_file('libs/matplotlibrc')
 
DIRECTIONS = ['Left', 'Up', 'Right', 'Down', 'No move']

def train_lda(trials: npt.NDArray,
              trial_labels: npt.NDArray,
              select_features: bool=True,
              n_features_to_select: int=100,
              n_folds: int=0):
    '''
    n_folds < 2 == leave-one-out cross validation
    '''

    n_trials, _, _ = trials.shape
    n_folds = n_trials if n_folds < 2 else n_folds

    y_true = trial_labels[:, np.newaxis]

    y_pred = []
    folds = np.array_split(np.arange(y_true.size), n_folds)
    for test_fold in folds:
        x_train = np.delete(trials, test_fold, axis=0)
        x_test = trials[test_fold] # copy?
        y_train = np.delete(y_true, test_fold)

        # z_score per block in training set
        n_samples = x_train.shape[0]
        for s, e in zip(np.arange(0, n_samples, 100),
                        np.arange(100, n_samples+100, 100)):
            x_train[s:e] = (x_train[s:e] - x_train[s:e].mean(axis=0)) / (x_train[s:e].std(axis=0) + 1e-6)

        mean = x_train.mean(axis=(0, 1))
        std = x_train.std(axis=(0, 1))

        x_train = (x_train - mean) / (std + 1e-8)

        x_test = (x_test - x_test.mean(axis=0)) / (x_test.std(axis=0) + 1e-6)  # zscore first to get into the same scale
        x_test = (x_test - mean) / (std + 1e-8)

        x_train = x_train.mean(axis=1)
        x_test = x_test.mean(axis=1)

        if select_features:
            selector = SelectKBest(score_func=f_classif,
                                   k=n_features_to_select)
            selector.fit(x_train, y_train)
            x_train = selector.transform(x_train)
            x_test = selector.transform(x_test)

        lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')
        lda.fit(x_train, y_train)

        y_pred.append(lda.predict(x_test))

    y_pred = np.concatenate(y_pred)[:, np.newaxis]
    return y_pred, y_true

def plot_confusion_matrix(y_true, y_pred, name, ax=None,
                          show_pixel_labels: bool=True,
                          show_colorbar: bool=True,
                          label_order: Callable[[str], str]=lambda x: x[0],
                          figsize=None
                          ):
    # Apply parameters
    unique_classes = np.unique(y_true)
    order = sorted(unique_classes, key=label_order)

    if not figsize:
        figsize = int(unique_classes.size * (2/3))
        figsize = (figsize, figsize)


    # get metrics
    class_idc = np.arange(unique_classes.size)

    score = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=order, normalize='true')

    # plot it
    labels_first_axis = DIRECTIONS * 5
    labelsize_sec_axis = 8
    labelsize_first_axis = 6.5
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(f'{name} | Acc: {score:.2f}', fontsize='large')
    im = ax.imshow(cm, vmin=0, vmax=1, cmap=cmc.lipari)
    ax.set_xlabel('Predicted class', fontsize='x-large', labelpad=15)
    ax.set_ylabel('True class', fontsize='x-large', labelpad=30)
    ax.set_xticks(class_idc, labels=labels_first_axis, rotation=90, fontsize=labelsize_first_axis)
    ax.set_yticks(class_idc, labels=labels_first_axis, fontsize=labelsize_first_axis)

    # Plot the secondary labels
    ax2_x = ax.secondary_xaxis(location=-0.16)
    ax2_x.set_xticks([2, 7, 12, 17, 22], labels=['Left', 'Up', 'Right', 'Down', 'No move'])
    ax2_x.tick_params('x', length=0, labelsize=labelsize_sec_axis, labelrotation=0)
    ax2_x.spines['bottom'].set_position(('axes', 40))
    ax2_x.spines['bottom'].set_linewidth(0)
    ax2_y = ax.secondary_yaxis(location=-0.16)
    ax2_y.set_yticks([2, 7, 12, 17, 22], labels=['left', 'up', 'right', 'down', 'no move'])
    ax2_y.tick_params('y', length=0, labelsize=labelsize_sec_axis, labelrotation=0)
    ax2_y.spines['left'].set_position(('axes', 10))
    ax2_y.spines['left'].set_linewidth(0)

    # plot the dividing lines
    ax2_x2 = ax.secondary_xaxis(location=0)
    ax2_x2.set_xticks([4.5, 9.5, 14.5, 19.5], labels=[])
    ax2_x2.tick_params('x', length=33, width=0.6)
    ax2_x2.spines['bottom'].set_linewidth(0)
    ax2_y2 = ax.secondary_yaxis(location=0)
    ax2_y2.set_yticks([4.5, 9.5, 14.5, 19.5], labels=[])
    ax2_y2.tick_params('y', length=33, width=0.6)
    ax2_y2.spines['bottom'].set_linewidth(0)

    # plot the labels in each square
    if show_pixel_labels:
        for ix, iy in product(class_idc, class_idc):
            value = cm[ix, iy]
            ax.text(iy, ix, 
                    f'{value:.1f}' if value > 0 else '', 
                    ha='center', va='center', color='white' if value > 0 else 'grey', fontsize='large')
    ax.invert_yaxis()
    if show_colorbar:
        colorbar = fig.colorbar(im, ax=ax, fraction=0.047, pad=0.02)
        colorbar.set_label('% Predicted', fontsize='medium')
    fig.tight_layout()

    return fig, ax

def classify_sweep(filepaths:list[Path],
                   trials_to_remove: list[int]=[],
                   electrodes_to_remove: list[int]=[],
                   electrodes_to_zero: list[int]=[],
                   channels_to_include: list[int]=[],
                   time_window_bins: list[int]=[0, 80],
                   smooth_width_ms: int=0,
                   compression_factor: int=1,
                   n_folds: int=0,
                   select_features: bool = True,
                   select_n_features: int = 100,
                   kwargs_plot: dict={} 
                   ):
    '''
    Trains a Gaussian Naive Bayes classifier using leave-one-out cross-validation.

    electrodes_to_remove and electrodes_to_zero are specific to electrodes and will be
    removed for each feature. e.g. if electrodes_to_remove=[10], then then 10th column
    for both threshold_crossings and spike_band_power will be removed. Note that this will
    shift the electrodes to the left, reducing the total number of dimensions. You need
    to account for that when supplying channels_to_include.
    The order of operations: 1) set electrodes_to_zero, 2) electrodes_to_remove, 3) channels_to_include

    Does not save or plot the confusion matrix. The fig and ax object are returned, so
    plot/save from where ever this function is called from.

    '''

    if not filepaths:
        raise ValueError('No files supplied.')

    existing_paths = np.array([path.exists() for path in filepaths])
    if not all(existing_paths):
        raise ValueError(f'Only paths as the following indices exist:', existing_paths)

    _, trials_go, cues = load_blocks(filepaths,
                                     electrodes_to_remove=electrodes_to_remove,
                                     electrodes_to_zero=electrodes_to_zero,
                                     compression_factor=compression_factor,
                                     smooth_width_ms=smooth_width_ms,
                                     go_start_offset_ms=0,
                                     go_end_offset_ms=0)
    trials = trials_go

    # Select data
    if channels_to_include:
        trials = trials[:, :, channels_to_include]

    start, stop = time_window_bins
    trials = trials[:, start:stop:, :]

    # Remove empty channels.
    n_channels = trials.shape[-1]
    is_empty = np.sum(trials[:, :, :n_channels//2], (0, 1)) == 0
    is_empty = np.concatenate([is_empty, is_empty])
    trials = trials[:, :, ~is_empty]

    y_pred, y_true = train_lda(trials,
                               cues,
                               select_features,
                               select_n_features,
                               n_folds)

    name_decoder = 'LDA + 5-fold cv |'
    name_selected_features = f'Top {select_n_features} features |' if select_features else ''
    full_name = f'{name_decoder} {name_selected_features}'
    fig, ax = plot_confusion_matrix(y_true, y_pred, full_name, **kwargs_plot)
    return fig, ax

def main(filepaths):

    savepath = Path('figure_output/confusion_matrices')
    savepath.mkdir(exist_ok=True, parents=True)
    kwargs_plot = {
        'show_pixel_labels': False,
        'show_colorbar': True,
        'label_order': lambda x: x[0],
        'figsize': (5, 5),
    }

    no_rl6d = {'non-rl6d': np.concatenate([np.arange(256), np.arange(320, 384)])}
    try:
        clusters = {
            'cluster 1': np.load('./figure_output/simnets/cluster_1_idc.npy'),
            'cluster 2': np.load('./figure_output/simnets/cluster_2_idc.npy'),
            'cluster 3': np.load('./figure_output/simnets/cluster_3_idc.npy'),
        }
        array_combinations = t18.all_channels | t18.hemisphere | t18.arrays | no_rl6d | clusters
    except Exception:
        print('Failed to load simnet cluster idc, make sure to run simnets first.')
        array_combinations = t18.all_channels | t18.hemisphere | t18.arrays | no_rl6d

    for name, channels in array_combinations.items():
        channels = list(np.concatenate([channels, channels + t18.N_ELECTRODES]))

        if name in ['left', 'v6d', 'mv6d', 'md6d', 'd6d']:
            kwargs_plot['label_order'] = lambda x: x[-1]
        else:
            kwargs_plot['label_order'] = lambda x: x[0]
        
        fig, ax = classify_sweep(filepaths,
                                 n_folds=5,
                                 trials_to_remove=[],
                                 electrodes_to_remove=[],
                                 channels_to_include=channels,
                                 time_window_bins=[20, 120],
                                 select_features=True,
                                 kwargs_plot=kwargs_plot)

        title = ax.get_title()
        ax.set_title(f'{name} - {title}')
        fig.tight_layout()
        fig.savefig(savepath/f'{name}.svg')
        plt.close('all')

if __name__=='__main__':
    filepaths = sorted(list(Path('../online_data/instructed_delay_task/rdb_to_mat').glob('*block*.mat')))
    main(filepaths)
