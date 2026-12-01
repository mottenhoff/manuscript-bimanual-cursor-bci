from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from scipy.stats import f_oneway, tukey_hsd

from libs import loading
from libs.maps import colors

mpl.rc_file('libs/matplotlibrc')

plot_colors = {'l':  tuple(colors.cursor_left_norm),
               'r': tuple(colors.cursor_right_norm),
               'b':  tuple(colors.cursor_both_norm)}

def get_group(idc, sessions, skip_first_n_trials=2):
    controls = ['control_1', 'control_2', 'control_3']
    get_metric = lambda k, data: [t[k] for t in data]

    results = defaultdict(list)
    for control, idx in zip(controls, idc):
        session_id = f'{control}_{idx}'
        trials = sessions[session_id]
        results['act'].append(np.mean(get_metric('acquisition_time', trials)[skip_first_n_trials:]))
        results['ael'].append(np.mean(get_metric('angle_errors_left', trials)[skip_first_n_trials:]))
        results['aer'].append(np.mean(get_metric('angle_errors_right', trials)[skip_first_n_trials:]))
        results['sr'].append(np.mean(get_metric('is_successful', trials)[skip_first_n_trials:]))
    
    return results

def plot_successrate_panel(ax, metrics, group_keys, group_labels, title, hs_labels):
    bar_width = 0.2
    x = np.arange(len(group_keys))
    suffixes = ['_l', '_r', '_b']

    for i, (suffix, label) in enumerate(zip(suffixes, hs_labels)):
        means = [np.mean(metrics[f'{g}{suffix}']['sr']) for g in group_keys]
        stds = [np.std(metrics[f'{g}{suffix}']['sr']) for g in group_keys]
        offset = (i - 1) * bar_width
        ax.bar(x + offset, means, bar_width,
               color='grey',
               edgecolor='black',
               label=label)
        ax.errorbar(x + offset, means, yerr=stds, linestyle='', color='black', fmt='.')

    ax.set_title(title, fontsize='xx-large')
    bar_positions = np.concatenate([x + (i - 1) * bar_width for i in range(len(hs_labels))])
    ax.set_xticks(bar_positions, labels=[label for label in hs_labels for _ in group_keys], fontsize='large')
    group_axis = ax.secondary_xaxis('bottom')
    group_axis.set_xticks(x, labels=group_labels, fontsize='x-large')
    group_axis.tick_params(length=0, pad=25)
    group_axis.spines['bottom'].set_visible(False)
    # Same x-span per group in both panels, so the bars get equal widths
    ax.set_xlim(-0.5, len(group_keys) - 0.5)
    ax.set_ylim(0, 1.05)
    yticks = np.linspace(0, 1, 6)
    ax.set_yticks(yticks, labels=[f'{l*100:.0f}' for l in yticks], fontsize='x-large')
    ax.set_ylabel('Successrate (%)', fontsize='xx-large')
    ax.spines[['top', 'right']].set_visible(False)
    return ax

def plot_successrate_bars(metrics, savepath):
    hs_labels = ['DL', 'NDR', 'Both']

    fig, (ax_uni, ax_bi) = plt.subplots(ncols=2, figsize=(10, 3.5), gridspec_kw={'width_ratios': [2, 1]})
    plot_successrate_panel(ax_uni, metrics, ['ul', 'ur'], ['Left hand', 'Right hand'], 'Unimanual', hs_labels)
    plot_successrate_panel(ax_bi, metrics, ['bl'], ['Bimanual'], 'Bimanual', hs_labels)

    fig.tight_layout()

    fig.savefig(savepath/f'successrate.svg')
    fig.savefig(savepath/f'successrate.png')

def plot_one_group(ax, metric, name):
    hs = name[-1]
    hand = name[1]

    x = metric['act']
    y = metric[f'ae{hand}']
     
    # print(name)
    # print(f'act: {np.mean(x):.3f} +- {np.std(x):.3f}')
    # print(f'ae{hand}: {np.mean(y):.3f} +- {np.std(y):.3f}')

    color = plot_colors['l'] if hand=='l' else plot_colors['r'] if hand=='r' else plot_colors['b']
    fillstyle = 'left' if hs=='l' else 'right' if hs=='r' else 'full'
    ax.plot(
        np.mean(x),
        np.mean(y),
        marker='D',
        markersize=15,
        fillstyle=fillstyle,
        markerfacecolor=color,
        markerfacecoloralt='white',
        markeredgecolor='black',
        zorder=2
    )
    ax.errorbar(
        x = np.mean(x),
        y = np.mean(y),
        xerr = np.std(x),
        yerr = np.std(y),
        elinewidth=.9,
        ecolor='black',
        zorder=3,
    )

    return ax

def plot_groups(data, savepath, type_='unimanual'):
    labels = ['Left hemisphere', 'Right hemisphere', 'Both hemispheres']
    xlabel = 'Acquisition time (s)'
    ylabel = 'Angular error (\u00B0)'
    fontsize= 'xx-large'
    xticks = [0, 5, 10, 15, 20]
    yticks = [0, 15, 30, 45, 60, 75, 90, 120, 150, 180]

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_title(type_.capitalize(), fontsize='xx-large')
    
    for name, metric in data.items():
        if name[0] != type_[0]:
            continue
        ax = plot_one_group(ax, metric, name)

    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.set_xticks(xticks, labels=map(str, xticks), fontsize='x-large')
    ax.set_yticks(yticks, labels=map(str, yticks), fontsize='x-large')
    ax.set_xlim(*((0, 11) if type_=='unimanual' else (9, 20)))
    ax.set_ylim(0, 70)

    # Color encodes the hand and the filled half the hemisphere, so each gets its own entries
    marker_kwargs = dict(marker='D', linestyle='', markersize=10, markeredgecolor='black', markerfacecoloralt='white')
    legend_handles = [Line2D([], [], markerfacecolor=plot_colors['l'], label='Left hand', **marker_kwargs),
                      Line2D([], [], markerfacecolor=plot_colors['r'], label='Right hand', **marker_kwargs)]
    for fillstyle, label in zip(['left', 'right', 'full'], labels):
        legend_handles.append(Line2D([], [], markerfacecolor='grey', fillstyle=fillstyle, label=label, **marker_kwargs))
    ax.legend(handles=legend_handles, loc='upper left', fontsize='large', frameon=False)
    fig.tight_layout()

    fig.savefig(savepath/f'speed_vs_accuracy_{type_}.svg')
    fig.savefig(savepath/f'speed_vs_accuracy_{type_}.png')

    return fig, ax

def run_stats(data, savepath, type_):
    ''' type: [unimanual, bimanual]'''
    task = 'u' if type_=='unimanual' else 'b'


    with open(savepath/f'stats_{type_}.txt', 'w') as f_obj:
        print(f'RUNNING STATS FOR {type_.upper()}', file=f_obj)
        
        # is there a difference in angle error for all groups?
        group = {key:value for key, value in data.items() if key[0] == task}
        ae = [v['ael' if k[1] == 'l' else 'aer'] for k, v in group.items()]

        f, p = f_oneway(*ae)
        print(f'Is there a difference in angle errors over groups? Anova: f={f:.3}, p={p:.3}', file=f_obj)
        if p<0.05:
            print(list(group.keys()), file=f_obj)
            t_hsd = tukey_hsd(*ae)
            print(f'which individual group is different?\n{t_hsd.pvalue=}\n{t_hsd.pvalue < 0.05}', file=f_obj)
            print(f'{t_hsd.statistic=}', file=f_obj)

        print('\n', file=f_obj)
        # is there a difference in acquisition time for all groups?
        group = {key:value for key, value in data.items() if key[0] == task}
        ac_time = [v['act'] for k, v in group.items()]
        if type_=='bimanual':
            ac_time = ac_time[:3]  # acquisition time is the same for left and right hand

        f, p = f_oneway(*ac_time)
        print(f'Is there a difference in acquisition time over groups? Anova: f={f:.3}, p={p:.3}', file=f_obj)
        if p<0.05:
            t_hsd = tukey_hsd(*ac_time)
            print(f'which individual group is different? {t_hsd.pvalue=}\n{t_hsd.pvalue < 0.05}', file=f_obj)
            print(f'{t_hsd.statistic=}', file=f_obj)

        print('\n', file=f_obj)
        # is there a difference in successrate time for all groups?
        group = {key:value for key, value in data.items() if key[0] == task}
        sr = [v['sr'] for _, v in group.items()]
        if type_=='bimanual':
            sr = sr[:3]  # acquisition time is the same for left and right hand

        for sri in sr:
            print(np.mean(sri), np.std(sri), file=f_obj)
        f, p = f_oneway(*sr)
        print(f'Is there a difference in success rate over groups? Anova: f={f:.3}, p={p:.3}', file=f_obj)
        if p<0.05:
            t_hsd = tukey_hsd(*sr)
            print(f'which individual group is different? {t_hsd.pvalue=}\n{t_hsd.pvalue < 0.05}', file=f_obj)
            print(f'{t_hsd.statistic=}', file=f_obj)

    return

def main():
    savepath = Path('./figure_output/controls_json')
    savepath.mkdir(exist_ok=True, parents=True)

    # Two earlier control sessions are left out: they used center-outs instead of the grid task as unimanual task
    controls = {
        'control_1': [
            # unileft uniright bileft biright
            (5, 1, 6, 6),  # Left hs
            (9, 8, 7, 7),  # Right hs
            (2, 3, 4, 4),  # Both hs
            ],
        'control_2': [
            (9, 10, 16, 16),
            (15, 8, 11, 11),
            (7, 14, 2, 2),
            ],
        'control_3': [
            (1, 4, 9, 9),
            (2, 8, 5, 5),
            (6, 7, 3, 3),
            ],
    }

    sessions = {}
    for name, session in controls.items():
        for block_nums in session:
            block_ids = [f'{name}_{block_num}' for block_num in block_nums]
            blocks = loading.load_block_metrics_from_json(block_ids, Path('./figure_output/individual_blocks'))
            sessions.update(blocks)

    groups = {
        'ul_l': [5, 9, 1],
        'ul_r': [9, 15, 6],
        'ul_b': [2, 7, 6],
        'ur_l': [1, 10, 4],
        'ur_r': [8, 8, 8],
        'ur_b': [3, 14, 7],
        'bl_l': [6, 16, 9],
        'bl_r': [7, 11, 5],
        'bl_b': [4, 2, 3],
        'br_l': [6, 16, 9],
        'br_r': [7, 11, 5],
        'br_b': [4, 2, 3]
    }


    metrics = {}
    for name, group in groups.items():
        metrics[name] = get_group(group, sessions, skip_first_n_trials=3)
    
    run_stats(metrics, savepath, 'unimanual')
    run_stats(metrics, savepath, 'bimanual')
    
    plot_groups(metrics, savepath, 'unimanual')
    plot_groups(metrics, savepath, 'bimanual')

    plot_successrate_bars(metrics, savepath)

    return
 
if __name__=='__main__':
    main()
