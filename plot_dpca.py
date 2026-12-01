from pathlib import Path
from collections import defaultdict
from itertools import product, combinations

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
import matplotlib as mpl

from libs.maps import t18_electrode_mapping as t18
from libs.maps import sweep_labels
from libs.maps import colors as sweep_colors
from libs.load_sweep import load_blocks

from libs.dPCA import dPCA

mpl.rc_file('libs/matplotlibrc')

def parse_cue(cue):
    return cue.split('\t')

def build_dpca_tensor(trials, cues):
    
    directions = sweep_labels.individual_cues
    dir_to_idx = {d: i for i, d in enumerate(directions)}

    n_directions = len(directions)
    n_trials, n_time, n_neurons = trials.shape  # 600, 170, 384
    
    # Group trials by condition
    trials_by_condition = defaultdict(list)
    
    for trial_idx in range(n_trials):
        left_dir, right_dir = parse_cue(cues[trial_idx])  # e.g.: '⇩', '⨯'
        idx_left =  dir_to_idx[left_dir]   # 2
        idx_right = dir_to_idx[right_dir] # 0
        
        trials_by_condition[(idx_left, idx_right)].append(trials[trial_idx])
    
    # 3. Average and build tensor
    n_trials_per_cue = len(trials_by_condition[(0, 0)])
    x = np.zeros((n_neurons, n_time, n_trials_per_cue, n_directions, n_directions))
    for i_left, i_right in product(np.arange(n_directions),
                                   np.arange(n_directions)):

        trials = trials_by_condition[(i_left, i_right)]  # list of arrays
        trials = np.stack(trials).transpose(2, 1, 0)
        x[:, :, :, i_left, i_right] = trials
    
    return x

def plot_explained_variance_bar(ev: dict,
                                marginalizations: list,
                                name: str,
                                savepath: Path):

    n_components = len(ev['component_var'])

    cmap = {'t': (0.5, 0.5, 0.5),
            'l': sweep_colors.hemisphere['left'],
            'r': sweep_colors.hemisphere['right'],
            'lr': sweep_colors.cursor_both_norm
            }
    labels = {'t': 'Condition independent',
              'l': 'Left hand',
              'r': 'Right hand',
              'lr': 'Left x right hand'
              }

    xlim = 15
    ylim = 25
    width = 0.7
    bottom = np.zeros(n_components)
    x = np.arange(n_components) + 1
    xticks = np.concatenate([[1], np.arange(5, n_components+1, 5)])
    yticks = np.arange(0, 101, 5)
    fig, ax = plt.subplots(figsize=(5, 5))
    for i, m_var in enumerate(ev['marg_var']):  # is the order guaranteed here?
        ax.bar(x, m_var, width, 
               label=labels[marginalizations[i]],
               bottom=bottom,
               color=cmap[marginalizations[i]])
        bottom += m_var
    ax.set_title('EV per marginalization')
    ax.set_xlabel('Component', fontsize='x-large')
    ax.set_ylabel('Explained variance (%)', fontsize='xx-large')
    ax.set_xticks(xticks, labels=xticks, fontsize='large')
    ax.set_yticks(yticks, labels=yticks, fontsize='large')
    ax.set_ylim(0, ylim)
    ax.set_xlim(0, xlim)
    ax.legend(frameon=False)  
    ax.set_box_aspect(True)
    fig.tight_layout()
    fig.savefig(savepath/f'explained_variance_bar_{name}.svg')

    return

def plot_cumulative_explained_variance(ev, marginalizations, name, savepath):

    cmap = {'t': (0.5, 0.5, 0.5),
            'l': sweep_colors.hemisphere['left'],
            'r': sweep_colors.hemisphere['right'],
            'lr': sweep_colors.cursor_both_norm
            }
    labels = {'t': 'Condition independent',
              'l': 'Left hand',
              'r': 'Right hand',
              'lr': 'Left x right hand'
              }
    plot_n_components = 15
    markersize = 10 
    markeredgecolor = 'white'
    markeredgewidth = 1.2

    x = np.arange(len(ev['cumulative_DPCA']))
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(5, 5))
    ax.plot(x, ev['cumulative_DPCA'], 'o-', 
            color='black', label='All', 
            markeredgecolor=markeredgecolor,
            markeredgewidth=markeredgewidth,
            markersize=markersize)
    
    for i, marg_ev in enumerate(ev['marg_var']):
        marg_name = marginalizations[i]
        ax.plot(x, np.cumsum(marg_ev), 'o-',
                color=cmap[marg_name],
                label=labels[marg_name],
                markeredgecolor=markeredgecolor,
                markeredgewidth=markeredgewidth,
                markersize=markersize)

    ax.plot(x, ev['cumulative_PCA'], 'o-', 
            color='red', label='pca', 
            markeredgecolor=markeredgecolor,
            markeredgewidth=markeredgewidth,
            markersize=markersize)

    ax.set_title(name, fontsize='xx-large')
    ax.set_xticks(x)
    ax.set_xlabel('dPC', fontsize='x-large')
    ax.set_ylabel('Explained variance (%)', fontsize='x-large')
    ax.set_ylim(0, 100)
    ax.set_xlim(0, plot_n_components)
    ax.tick_params(which='both', labelsize='x-large')
    ax.legend(frameon=False)
    ax.set_box_aspect(True)
    fig.tight_layout()
    fig.savefig(savepath/f'cumulative_ev_{name}.svg')

    print(f"Total cumulative explained variance for marginalization {name}:", ev['cumulative_DPCA'])
    return fig, ax

def print_and_plot_explained_variance_per_marg(dpca, evs, name, savepath):

    marg_vars = dict(zip( list(dpca.marginalizations.keys()),  # keys are ordered by entry (orderedDict)
                         np.sum(evs['marg_var'], axis=1)))

    interpretations = {
        't': 'condition-independent (timing/go cue)',
        'l': 'left arm direction',
        'r': 'right arm direction',
        'lr': 'left x right interaction / bimanual'
    }

    bar_labels = {
        't': 'Cond. ind.',
        'l': 'Left',
        'r': 'Right',
        'lr': 'Left x Right'
    }
    colors = [
        (0.5, 0.5, 0.5),
        sweep_colors.hemisphere['left'],
        sweep_colors.hemisphere['right'],
        sweep_colors.cursor_both_norm
    ]

    x = np.array([bar_labels[k] for k in marg_vars.keys()])
    y = np.array(list(marg_vars.values()))
    order = np.argsort(y)
    fig, ax = plt.subplots(figsize=(5,5))
    ax.barh(x[order], y[order],
            color=[colors[i] for i in order])
    ax.set_xlabel('Explained variance (%)')
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_xlim(0, 35)
    ax.set_box_aspect(True)
    fig.tight_layout()
    fig.savefig(savepath/f'explained_variance_per_marg_{name}.svg')
    
    with open(savepath/f'explained_variance_{name}.txt', 'w') as f:

        for marg, ev in marg_vars.items():
            interp = interpretations.get(marg, '')
            print(f"  '{marg:3s}': {ev:6.2f}%  — {interp}", file=f)

        print(f"\n  Total: {sum(marg_vars.values()):.2f}%", file=f)

def plot_1d(dpcs: dict,
            dim: int,
            cues: npt.NDArray,
            savepath: Path,
            color_by_left_hand: list=[],
            color_by_right_hand: list=[],
            sort_by_right_hand: list=[],
            bin_size_ms: int=10,
            smoothing_bins_ms: int = 80
            ):

    cue_labels = sweep_labels.individual_cues
    
    n_directions = len(cue_labels)
    directions = np.arange(n_directions)
    dir_mesh = list(product(directions, directions))

    n_pcs, n_left_hand, n_right_hand, n_bins = dpcs['t'].shape
    time = np.arange(0, n_bins * bin_size_ms, bin_size_ms)

    fig, axs = plt.subplots(nrows=1, ncols=4, layout='compressed', figsize=(12, 5))
    fig.suptitle(f'dPC {dim+1} over time')

    for ax, (m, dpc) in zip(axs.flatten(), dpcs.items()):
        for dir_left, dir_right in dir_mesh:
            cue = f'{cue_labels[dir_left]}\t{cue_labels[dir_right]}'

            if m in color_by_left_hand:
                color = sweep_colors.color_by_left_hand_direction(cue)
            elif m in color_by_right_hand:
                color = sweep_colors.color_by_right_hand_direction(cue)
            else:
                color = 'darkgrey'

            label = cue.replace('\t', ' ')
            ax.plot(time, dpc[dim, dir_left, dir_right, :], 
                    label=label,
                    color=color,
                    linewidth=2.5)

        ax.axvline(1400-smoothing_bins_ms, color='black', linestyle='dashed')  # -80 to correct for smoothing
        xticks = np.array([0, 900, 1400, 1900, 2900]) - smoothing_bins_ms
        ax.set_xticks(xticks)
        ax.set_xticklabels([-1400, -500, 0, 500, 1500])

        ax.set_xlabel('Time (ms)')
        ax.set_ylabel(f'dPC{dim+1}')
        ax.set_title(m)
        ax.set_box_aspect(True)

    fig.savefig(savepath/f'pc{dim+1}_over_time_{m}.svg')

    return

def plot_2d(dpcs: dict,
            dims: list[int],
            cues: npt.NDArray,
            savepath: Path,
            color_by_left_hand: list=[],
            color_by_right_hand: list=[],
            sort_by_right_hand: list=[],
            bin_size_ms: int=10,
            plot_mean=False,
            ):

    dim_1, dim_2 = dims

    cue_labels = sweep_labels.individual_cues
    n_directions = len(cue_labels)
    directions = np.arange(n_directions)
    dir_mesh = list(product(directions, directions))

    fig, axs = plt.subplots(nrows=1, ncols=4, layout='compressed', figsize=(12, 5))
    fig.suptitle(f'dPC{dim_1+1} vs dpc{dim_2+1}')

    for ax, (m, m_dpc) in zip(axs.flatten(), dpcs.items()):
        for dir_left, dir_right in dir_mesh:
            cue = f'{cue_labels[dir_left]}\t{cue_labels[dir_right]}'

            if m in color_by_left_hand:
                color = sweep_colors.color_by_left_hand_direction(cue)
            elif m in color_by_right_hand:
                color = sweep_colors.color_by_right_hand_direction(cue)
            else:
                color = 'darkgrey'

            label = cue.replace('\t', '')
            if not plot_mean:
                ax.plot(m_dpc[dim_1, dir_left, dir_right, :],
                        m_dpc[dim_2, dir_left, dir_right, :],
                        label=label,
                        color=color,
                        linewidth=3)
            else:
                ax.scatter(m_dpc[dim_1, dir_left, dir_right, :].mean(), 
                           m_dpc[dim_2, dir_left, dir_right, :].mean(),
                           label=label,
                           color=color,
                           linewidth=3)
                ax.text(m_dpc[dim_1, dir_left, dir_right, :].mean()+0.07,
                        m_dpc[dim_2, dir_left, dir_right, :].mean()+0.07, 
                        label,
                        fontsize='large')

        ax.set_box_aspect(True)
        ax.set_xlabel(f'dPC{dim_1+1}')
        ax.set_ylabel(f'dPC{dim_2+1}')
        ax.set_title(m)
        ax.set_box_aspect(True)

        figure_name = f'pc{dim_1+1}_vs_pc{dim_2+1}{"_mean" if plot_mean else ''}'
    fig.savefig(savepath/f'{figure_name}.svg')

    return fig, ax

def plot_3d(dpcs: dict,
            dims: list[int],
            cues: npt.NDArray,
            savepath: Path,
            color_by_left_hand: list=[],
            color_by_right_hand: list=[],
            sort_by_right_hand: list=[],
            bin_size_ms: int=10,
            ):

    dim_1, dim_2, dim_3 = dims

    cue_labels = sweep_labels.individual_cues
    n_directions = len(cue_labels)
    directions = np.arange(n_directions)
    dir_mesh = list(product(directions, directions))

    for m, dpcs in dpcs.items():

        fig = plt.figure(figsize=(12, 12))
        fig.suptitle(f'pc{dim_1+1} x pc{dim_2+1} x pc{dim_3+1}')
        ax = fig.add_subplot(111, projection='3d')

        for dir_left, dir_right in dir_mesh:
            cue = f'{cue_labels[dir_left]}\t{cue_labels[dir_right]}'

            if m in color_by_left_hand:
                color = sweep_colors.color_by_left_hand_direction(cue)
            elif m in color_by_right_hand:
                color = sweep_colors.color_by_right_hand_direction(cue)

            label = cue.replace('\t', ' ')
            ax.plot(dpcs[dim_1, dir_left, dir_right, :], 
                    dpcs[dim_2, dir_left, dir_right, :],
                    dpcs[dim_3, dir_left, dir_right, :],
                    label=label, color=color, linewidth=3)
        if m in sort_by_right_hand:
            ax.legend()
            handles, labels = ax.get_legend_handles_labels()
            labels, handles = zip(*sorted(zip(labels, handles), key=lambda l: l[0][-1]))
            ax.legend(handles, labels, fontsize='small')
        else:
            ax.legend(fontsize='small')
        ax.set_xlabel(f'dPC{dim_1+1})')
        ax.set_ylabel(f'dPC{dim_2+1})')
        ax.set_zlabel(f'dPC{dim_3+1})')
        ax.set_title(m)

        fig.savefig(savepath/f'pc{dim_1+1}_vs_pc{dim_2+1}_vs_pc{dim_3+1}_{m}.svg')

    return fig, ax

def main(filepaths: list[Path]):
    main_savepath = Path('./figure_output/dpca/')
    main_savepath.mkdir(exist_ok=True, parents=True)

    n_components = 10  # Per marginalization
    comparisons = t18.all_channels | t18.hemisphere | t18.arrays

    for name, elec_idc in comparisons.items():
        print(name)
        savepath = main_savepath/name
        savepath.mkdir(exist_ok=True, parents=True)

        trials_cue, trials_go, cues = load_blocks(filepaths, 
                                                  go_start_offset_ms=-1400,   # fig.5e,f
                                                  # go_start_offset_ms=0,     # fig.5a-d
                                                  smooth_width_ms=80)


        x = build_dpca_tensor(trials_go, cues)
        x = x[elec_idc]
        x = x.transpose(2, 0, 3, 4, 1)
        x -= x.mean(axis=(1, 2, 3, 4), keepdims=True)  # Recenter each electrode at 0

        dpca =  dPCA.dPCA(labels='lrt',
                          join={'l': ['l', 'lt'],
                                'r': ['r', 'rt'],
                                'lr': ['lr', 'lrt']},
                          n_components=n_components,
                          regularizer='auto')
        dpca.protect = ['t']

        xmean = x.mean(axis=0)
        z = dpca.fit_transform(xmean, x)  # out: n_pcs, n_left_cues, n_right_cues, time
        explained_variance = dpca.explained_variance(xmean)

        marginalizations = list(dpca.marginalizations.keys())
        plot_explained_variance_bar(explained_variance, marginalizations, name, savepath)
        plot_cumulative_explained_variance(explained_variance, marginalizations, name, savepath)
        print_and_plot_explained_variance_per_marg(dpca, explained_variance, name, savepath)

        dims = [0, 1, 2]
        for dim in dims:
            plot_1d(z, dim, cues, savepath,
                    color_by_left_hand=['l', 'tl', 'lr', 'tlr', 't'],
                    color_by_right_hand=['r', 'tr'],
                    sort_by_right_hand=['r', 'tr', 'lr', 'tlr', 't'])

        for dim1, dim2 in combinations(dims, 2):
            plot_2d(z, [dim1, dim2], cues, savepath, 
                    color_by_left_hand=['l', 'tl', 'lr', 'tlr', 't'],
                    color_by_right_hand=['r', 'tr'],
                    sort_by_right_hand=['r', 'tr', 'lr', 'tlr', 't'],
                    plot_mean=True
                    )

        plot_3d(z, dims, cues, savepath, 
                color_by_left_hand=['l', 'tl', 'lr', 'tlr', 't'],
                color_by_right_hand=['r', 'tr'],
                sort_by_right_hand=['r', 'tr', 'lr', 'tlr', 't'])

        plt.close('all')

if __name__=='__main__':

    filepaths = sorted(list(Path('../online_data/instructed_delay_task/rdb_to_mat').glob('*block*.mat')))
    main(filepaths)
