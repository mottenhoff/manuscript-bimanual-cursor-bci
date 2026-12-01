from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import cmcrameri.cm as cmc
import scipy.stats as stats

from libs import loading
from libs.maps import colors

TRIAL_DURATION_S = 20
BIN_SIZE_S = 0.020
TRIAL_TIMEOUT = TRIAL_DURATION_S - BIN_SIZE_S
COL = 14
W   = 10

RAPID_CALIBRATION_BLOCKS = [0, 1, 2, 3, 4, 5, 10, 13, 22]
MARKER_PARAMS = dict(
    s=100,
    edgecolor='white',
    linewidth=1,
    zorder=3,
)

mpl.rc_file('libs/matplotlibrc')

def ci(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    se = stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return h

def nanmean_excl_sentinel(vals, sentinel=-1):
    filtered = [v for v in vals if v != sentinel]
    return np.mean(filtered) if filtered else np.nan

def get_nanCI(vals):
    return 1.96 * (np.std(vals) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan

def extract_block_metrics(block):
    def trial_vals(key):
        return [t[key] for t in block]
    def cursor_vals(side, key):
        return [t[f'cursor_metrics_{side}'][key] for t in block]

    return {
        'successrate':   np.mean(trial_vals('is_successful')),
        'ae_left':       nanmean_excl_sentinel(trial_vals('angle_errors_left')),
        'ae_right':      nanmean_excl_sentinel(trial_vals('angle_errors_right')),
        'ae_both':       nanmean_excl_sentinel(trial_vals('angle_errors_left') + trial_vals('angle_errors_right')),
        'ttt_left':      nanmean_excl_sentinel(trial_vals('time_to_target_left')),
        'ttt_right':     nanmean_excl_sentinel(trial_vals('time_to_target_right')),
        'ttt_both':      nanmean_excl_sentinel(trial_vals('time_to_target_left') + trial_vals('time_to_target_right')),
        'acq_time':      nanmean_excl_sentinel(trial_vals('acquisition_time')),
        'acq_time_ci':   get_nanCI(trial_vals('acquisition_time')),
        'odc_left':      np.mean(cursor_vals('left',  'odc')),
        'odc_right':     np.mean(cursor_vals('right', 'odc')),
        'mdc_left':      np.mean(cursor_vals('left',  'mdc')),
        'mdc_right':     np.mean(cursor_vals('right', 'mdc')),
        'dr_left':       np.mean(cursor_vals('left',  'dr')),
        'dr_right':      np.mean(cursor_vals('right', 'dr')),
        'me_left':       np.mean(cursor_vals('left',  'me')),
        'me_right':      np.mean(cursor_vals('right', 'me')),
        'mv_left':       np.mean(cursor_vals('left',  'mv')),
        'mv_right':      np.mean(cursor_vals('right', 'mv')),
        'teph_left':     np.mean(cursor_vals('left',  'teph')),
        'teph_right':    np.mean(cursor_vals('right', 'teph')),
        'teph_both':     np.mean(cursor_vals('left', 'teph') + cursor_vals('right', 'teph')),
    }

def print_session_metrics(session_name, session, savepath):
    block_metrics = {name: extract_block_metrics(block) for name, block in session.items()}
    all_keys = list(next(iter(block_metrics.values())).keys())

    output_path = savepath/f"metrics_{session_name}.txt"

    with open(output_path, "w") as f:
        def p(*args, **kwargs):
            print(*args, **kwargs, file=f)

        for block_name, m in block_metrics.items():
            p(f"\n── {block_name} {'─' * max(0, 50 - len(str(block_name)))}")
            rows = [
                ("success",  f"{m['successrate']:.2%}",  ""),
                ("acq_time", f"{m['acq_time']:.3f}",      ""),
                ("ae",       f"{m['ae_left']:.2f}",        f"{m['ae_right']:.2f}"),
                ("ttt",      f"{m['ttt_left']:.3f}",       f"{m['ttt_right']:.3f}"),
                ("ae_both",  f"{m['ae_both']:.2f}",   ""),
                ("ttt_both", f"{m['ttt_both']:.3f}",  ""),
                ("odc",      f"{m['odc_left']:.1f}",       f"{m['odc_right']:.1f}"),
                ("mdc",      f"{m['mdc_left']:.1f}",       f"{m['mdc_right']:.1f}"),
                ("dr",       f"{m['dr_left']:.3f}",        f"{m['dr_right']:.3f}"),
                ("me",       f"{m['me_left']:.4f}",        f"{m['me_right']:.4f}"),
                ("mv",       f"{m['mv_left']:.4f}",        f"{m['mv_right']:.4f}"),
                ("teph",     f"{m['teph_left']:.2f}",      f"{m['teph_right']:.2f}"),
                ("teph_both", f"{m['teph_both']:.2f}", ""),
            ]
            p(f"  {'metric':<{COL}} {'left':>{W}} {'right':>{W}}")
            p(f"  {'-'*COL} {'-'*W} {'-'*W}")
            for label, left, right in rows:
                p(f"  {label:<{COL}} {left:>{W}} {right:>{W}}")

        p(f"\n{'═'*52}")
        p(f"  SESSION SUMMARY  (n={len(block_metrics)} blocks)")
        p(f"{'═'*52}")
        p(f"  {'metric':<{COL}} {'mean':>{W}} {'std':>{W}}")
        p(f"  {'-'*COL} {'-'*W} {'-'*W}")
        for key in all_keys:
            vals = [m[key] for m in block_metrics.values() if not np.isnan(m[key])]
            mean = np.mean(vals) if vals else np.nan
            std  = np.std(vals)  if vals else np.nan
            p(f"  {key:<{COL}} {mean:>{W}.3f} {std:>{W}.3f}")


    return


def get_CI(s, alpha=0.05, return_CI=False):

    if len(set(s)) <= 1:
        return 0.0

    ci = stats.t.interval(1-alpha, len(s)-1, loc=np.mean(s), scale=stats.sem(s))
    interval_size = np.mean(s) - ci[0]

    if return_CI:
        return ci

    return interval_size

def plot_speed_vs_accuracy_single_session(ax,
                                          session,
                                          session_name,
                                          color,
                                          show_error_bars: bool=False):

    for i, (_, block) in enumerate(session.items()):

        acquisition_time = [trial['acquisition_time'] for trial in block]
        angle_errors_left =  [trial['angle_errors_left'] for trial in block]
        mean_angle_error_left = np.mean([ae for ae in angle_errors_left if ae != -1])

        angle_errors_right =  [trial['angle_errors_right'] for trial in block]
        mean_angle_error_right = np.mean([ae for ae in angle_errors_right if ae != -1])

        x = np.mean(acquisition_time)
        y = np.mean([mean_angle_error_left, mean_angle_error_right])
        xerr = 0
        yerr = 0

        ax.errorbar(
            x=x, y=y, xerr=xerr, yerr=yerr,
            fmt = 'o',
            ecolor= 'black',
            elinewidth= 0 if not show_error_bars else None,  # None uses default value
            markersize = 12,
            label=session_name if i == 0 else None,
            markerfacecolor=color,
            markeredgecolor=color,
        )

    return ax

def run_stats(sessions):
    hc = sessions[-1]
    s14 = sessions[1]
    s15 = sessions[2]

    bci_aes = []
    for session in [s14, s15]:
        for block in session.values():
            bci_aes += [trial['angle_errors_right'] for trial in block]
            bci_aes += [trial['angle_errors_left'] for trial in block]
    bci_aes = [ae for ae in bci_aes if ae != -1]

    hc_aes = []
    for block in hc.values():
        hc_aes += [trial['angle_errors_right'] for trial in block]
        hc_aes += [trial['angle_errors_left'] for trial in block]
    hc_aes = [ae for ae in hc_aes if ae != -1]

    t, p = stats.ttest_ind(bci_aes, hc_aes)

    return

def plot_speed_vs_accuracy(sessions: list[dict],
                           savepath: Path,
                           session_names: list[str],
                           show_error_bars=True,
                           markersize_by_success_trials=False,
                           normalize=False,
                           max_value_speed=20,
                           max_value_accuracy=180) -> None:
    '''plots the speed and accuracy tradeoff for each blocks.
        errorbars are std over trials in block
        colored by order in blocks

        Expected columns in block: ['angle_error_left_median', 'angle_error_right_median',
                                    'angle_error_left_std', 'angle_error_right_std',
                                    'is_successful_trial', 'time_to_target']
    '''

    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(5, 5))
    ax.set_title('Bimanual cursor', fontsize='xx-large')
    ax.grid()


    colors = [cmc.batlow(i) for i in [0, 0.4, 0.6, 0.8, 1.0]]
    color_map = dict(zip(session_names, colors))
    for session_name, session in zip(session_names, sessions):
        ax = plot_speed_vs_accuracy_single_session(ax, session, session_name, color_map[session_name])


    xlabel = 'Acquisition time (s)'
    ylabel = 'Angle error (\u00B0)'
    xticklabels = np.arange(0, 21, 5)
    yticklabels = np.arange(0, 181, 15)
    ax.set_xlabel(xlabel, fontsize='xx-large')
    ax.set_ylabel(ylabel, fontsize='xx-large')

    ax.set_xticks(xticklabels, labels=xticklabels, fontsize='xx-large')
    ax.set_yticks(yticklabels, labels=yticklabels, fontsize='xx-large')

    ax.set_xlim(3, 20)
    ax.set_ylim(15, 100)
    ax.legend(loc='upper left', frameon=False, fontsize='x-large')
    fig.tight_layout()


    fig.savefig(savepath/f'speed_vs_accuracy_json.png')
    fig.savefig(savepath/f'speed_vs_accuracy_json.svg')
    
    return

def plot_one_session_angle_error(session, savepath, name):

    means_left = []
    CIs_left = []
    means_right = []
    CIs_right = []

    for block_name in sorted(session, key=lambda x: int(x.split('_')[-1])):
        block = session[block_name]
        print(block_name)

        angle_errors_left =  [trial['angle_errors_left'] for trial in block]
        angle_errors_left = [ae for ae in angle_errors_left if ae != -1]
        means_left.append(np.mean(angle_errors_left))
        CIs_left.append(get_CI(angle_errors_left))

        angle_errors_right =  [trial['angle_errors_right'] for trial in block]
        angle_errors_right = [ae for ae in angle_errors_right if ae != -1]
        print(np.std(angle_errors_left))
        print(np.std(angle_errors_right))

        means_right.append(np.mean(angle_errors_right))
        CIs_right.append(get_CI(angle_errors_right))

    x = np.arange(len(session))
    block_names = [f"B{b.split('_')[-1]}" for b in session.keys()]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.errorbar(x, means_left, yerr=CIs_left,
                fmt='o-',
                linewidth=2,
                color=colors.left,
                ecolor=colors.left,
                elinewidth=2,
                markeredgecolor='white',
                markeredgewidth=1.5,
                markersize=15,
                label='left',
                )
    ax.errorbar(x, means_right, yerr=CIs_right,
                fmt='o-',
                linewidth=2,
                color=colors.right,
                ecolor=colors.right,
                elinewidth=2,
                markeredgecolor='white',
                markeredgewidth=1.5,
                markersize=15,
                label='right',
                )
    ax.set_title(name, fontsize='xx-large')
    ax.set_xticks(x)
    ax.set_xticklabels(block_names, fontsize='x-large')
    yticks = np.arange(0, 181, 30)
    ax.set_yticks(yticks, labels=yticks, fontsize='x-large')
    ax.set_xlabel('Block', fontsize='xx-large')
    ax.set_ylabel('Angle error (\u00B0)', fontsize='xx-large')
    ax.grid(visible=True, axis='y', zorder=1, alpha=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.legend(frameon=False)
    fig.tight_layout()

    fig.savefig(savepath/f'mean_median_angle_error_CI_{name}_json.png')
    fig.savefig(savepath/f'mean_median_angle_error_CI_{name}_json.svg')

    return

def plot_one_session_teph(session, savepath, name):

    means_left = []
    CIs_left = []
    means_right = []
    CIs_right = []

    for block_name in sorted(session, key=lambda x: int(x.split('_')[-1])):
        block = session[block_name]

        teph_left = []
        teph_right = []
        for i, trial in enumerate(block):
            # include only succesful trials?
            # cursor doesnt reset in session 1. So only include teph is cursor has hit target
            # time to target value is wrong if ae = -1
            if trial['trial_type'] != 'right':  # negation to include both left and both
                if trial['time_to_target_left'] > 0:
                    teph_left.append(trial['cursor_metrics_left']['teph'])

            if trial['trial_type'] != 'left':
                if trial['time_to_target_right'] > 0:
                    teph_right.append(trial['cursor_metrics_right']['teph'])


        means_left.append(np.mean(teph_left))
        CIs_left.append(get_CI(teph_left))
        means_right.append(np.mean(teph_right))
        CIs_right.append(get_CI(teph_right))


    x = np.arange(len(session))
    block_names = [f"B{b.split('_')[-1]}" for b in session.keys()]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.errorbar(x, means_left, yerr=CIs_left,
                fmt='o-',
                linewidth=2,
                color=colors.left,
                ecolor=colors.left,
                elinewidth=2,
                markeredgecolor='white',
                markeredgewidth=1.5,
                markersize=15,
                )
    ax.errorbar(x, means_right, yerr=CIs_right,
                fmt='o-',
                linewidth=2,
                color=colors.right,
                ecolor=colors.right,
                elinewidth=2,
                markeredgecolor='white',
                markeredgewidth=1.5,
                markersize=15,
                )
    ax.set_title(name, fontsize='xx-large')
    ax.set_xticks(x)
    ax.set_xticklabels(block_names, fontsize='x-large')
    yticks = np.arange(0, 6, 1)
    ax.set_yticks(yticks, labels=yticks, fontsize='x-large')
    ax.set_xlabel('Block', fontsize='xx-large')
    ax.set_ylabel('Target exits / hit (#)', fontsize='xx-large')
    ax.grid(visible=True, axis='y', zorder=1, alpha=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, 5)
    fig.tight_layout()
    fig.savefig(savepath/f'mean_mean_teph_CI_{name}_json.png')
    fig.savefig(savepath/f'mean_mean_teph_CI_{name}_json.svg')
    return

def extract_trial_day(session_str):
    # Block ids are formatted as td<trial day>_<block num>, e.g. td23_7
    return int(session_str.split('_')[0].removeprefix('td'))

def calculate_metric(block, metric_name):

    if metric_name == 'is_successful':
        pass
    elif metric_name == 'acquisition_time':
        pass
    elif metric_name == 'angle_error':
        pass
    elif metric_name == 'teph':
        pass

def plot_acquisition_time(sessions: list, savepath: Path) -> None:

    results = {}
    for session in sessions:
        for block_id, block in session.items():
            successrate = [trial['acquisition_time'] for trial in block]
            results[block_id] = [successrate]
    
    results = sorted(
        results.items(),
        key=lambda item: (extract_trial_day(item[0]), int(item[0].split('_')[1]))
    )


    # if inupt sessions are s15 and s16
    s15 = [np.hstack(s) for _, s in results[:9]]
    s16 = [np.hstack(s) for _, s in results[9:]]
    t, p = stats.ttest_ind(np.hstack(s15), np.hstack(s16))
    print('s15 vs s16 acqtime', f'{t:.5f}', f'{p:.5f}')

    mean_values = [np.mean(score) for _, score in results]
    print('acqtime', np.mean(mean_values), np.std(mean_values))

    n_blocks = len(results)
    x = np.arange(n_blocks)
    y = np.array([np.mean(score) for _, score in results])
    y_ci = np.array([ci(score[0]) for _, score in results])

    xticklabels = [extract_trial_day(block_id) for block_id, _ in results]
    u, major_tick_pos = np.unique(xticklabels, return_index=True)


    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, '-', color='black')
    ax.scatter(x, y, color='black', **MARKER_PARAMS)
    ax.fill_between(x, y-y_ci, y+y_ci, alpha=0.15, color='black')

    minor_tick_pos = [i for i in x if i not in major_tick_pos]
    ax.set_xticks(major_tick_pos, labels=u)
    ax.set_xticks(minor_tick_pos, minor=True)
    ax.set_yticks([float(f'{i:.1f}') for i in np.arange(0, 20.01, 2)])
    ax.tick_params(which='major', length=12, width=1.5, labelsize='x-large')
    ax.tick_params(which='minor', length=6, width=1.5)


    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(-0.5, 20)
    ax.axhline(0, color='black', linestyle=':')
    ax.set_xlabel('Trial day', fontsize='xx-large')
    ax.set_ylabel('Acquisition time (s)', fontsize='xx-large')
    fig.tight_layout()
    fig.legend(loc='lower right', frameon=False)
    fig.savefig(savepath/'acquisition_time.svg')

def plot_teph(sessions: list, savepath: Path) -> None:

    results = {}
    for session in sessions:
        for block_id, block in session.items():
            ae_left = [trial['cursor_metrics_left']['teph'] for trial in block]
            ae_right = [trial['cursor_metrics_right']['teph'] for trial in block]
            results[block_id] = [ae_left, ae_right]
    
    results = sorted(
        results.items(),
        key=lambda item: (extract_trial_day(item[0]), int(item[0].split('_')[1]))
    )

    mean_values = [np.mean(score) for _, score in results]
    print('teph', np.mean(mean_values), np.std(mean_values))

    n_blocks = len(results)
    x = np.arange(n_blocks)
    y = np.array([[np.mean(score[0]), np.mean(score[1])] for _, score in results])
    y_std = np.array([[np.std(score[0]), np.std(score[1])] for _, score in results])
    y_ci = np.array([[ci(score[0]), ci(score[1])] for _, score in results])
    xticklabels = [extract_trial_day(block_id) for block_id, _ in results]
    u, major_tick_pos = np.unique(xticklabels, return_index=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, y[:, 0]-y_ci[:, 0], y[:, 0]+y_ci[:, 0], alpha=0.15, color='blue')
    ax.fill_between(x, y[:, 1]-y_ci[:, 1], y[:, 1]+y_ci[:, 1], alpha=0.15, color='red')
    ax.plot(x, y[:, 0], '-', color='black')
    ax.plot(x, y[:, 1], '-', color='black')
    ax.scatter(x, y[:, 0], color=colors.left, label='Left cursor', **MARKER_PARAMS)
    ax.scatter(x, y[:, 1], color=colors.right, label='Right Cursor', **MARKER_PARAMS)

    minor_tick_pos = [i for i in x if i not in major_tick_pos]

    ax.set_xticks(major_tick_pos, labels=u)
    ax.set_xticks(minor_tick_pos, minor=True)
    ax.set_yticks(np.arange(0, 5))

    ax.tick_params(which='major', length=12, width=1.5, labelsize='x-large', pad=5)
    ax.tick_params(which='minor', length=6, width=1.5, labelsize='x-large', pad=0)

    ax.spines[['top', 'right']].set_visible(False)
    ax.axhline(0, color='black', linestyle=':')
    ax.set_ylabel('Target exits / hit (#)', fontsize='xx-large')
    ax.set_xlabel('Trial day', fontsize='xx-large')
    fig.tight_layout()
    fig.legend(loc='outside right upper', frameon=False, fontsize='xx-large')
    fig.savefig(savepath/'teph.svg')

def plot_angle_error(sessions: list, savepath: Path) -> None:

    results = {}
    for session in sessions:
        for block_id, block in session.items():
            ae_left = [trial['angle_errors_left'] for trial in block]
            ae_left = [ae for ae in ae_left if ae != -1]
            ae_right = [trial['angle_errors_right'] for trial in block]
            ae_right = [ae for ae in ae_right if ae != -1]
            results[block_id] = [ae_left, ae_right]
    
    results = sorted(
        results.items(),
        key=lambda item: (extract_trial_day(item[0]), int(item[0].split('_')[1]))
    )

    mean_values = [np.mean(np.hstack(score)) for _, score in results]
    std_values = [np.std(np.hstack(score)) for _, score in results]
    ci_values = [ci(np.hstack(score)) for _, score in results]
    print('ae', np.mean(mean_values), np.std(mean_values))

    n_blocks = len(results)
    x = np.arange(n_blocks)
    y = np.array([[np.mean(score[0]), np.mean(score[1])] for _, score in results])
    y_std = np.array([[np.std(score[0]), np.std(score[1])] for _, score in results])
    y_ci = np.array([[ci(score[0]), ci(score[1])] for _, score in results])
    xticklabels = [extract_trial_day(block_id) for block_id, _ in results]
    u, major_tick_pos = np.unique(xticklabels, return_index=True)


    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, y[:, 0]-y_ci[:, 0], y[:, 0]+y_ci[:, 0], alpha=0.15, color='blue')
    ax.fill_between(x, y[:, 1]-y_ci[:, 1], y[:, 1]+y_ci[:, 1], alpha=0.15, color='red')
    ax.plot(x, y[:, 0], '-', color='black')
    ax.plot(x, y[:, 1], '-', color='black')
    ax.scatter(x, y[:, 0], color=colors.left, label='Left cursor', **MARKER_PARAMS)
    ax.scatter(x, y[:, 1], color=colors.right, label='Right Cursor', **MARKER_PARAMS)

    minor_tick_pos = [i for i in x if i not in major_tick_pos]

    ax.set_xticks(major_tick_pos, labels=u)
    ax.set_xticks(minor_tick_pos, minor=True)

    ax.tick_params(which='major', length=12, width=1.5, labelsize='x-large', pad=5)
    ax.tick_params(which='minor', length=6, width=1.5, labelsize='x-large', pad=0)

    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, 180)
    ax.set_yticks(np.arange(0, 181, 30))
    ax.set_ylabel('Angle error (\u00B0)', fontsize='xx-large')
    ax.set_xlabel('Trial day', fontsize='xx-large')
    fig.tight_layout()
    fig.legend(loc='outside right upper', frameon=False, fontsize='xx-large')
    fig.savefig(savepath/'angle_errors.svg')

def plot_successrate(sessions: list, savepath: Path) -> None:

    results = {}
    for session in sessions:
        for block_id, block in session.items():
            n_trials = len(block)
            successrate = sum([trial['is_successful'] for trial in block]) / n_trials
            results[block_id] = successrate
    
    results = sorted(
        results.items(),
        key=lambda item: (extract_trial_day(item[0]), int(item[0].split('_')[1]))
    )

    mean_values = [score for _, score in results]
    print('srate', np.mean(mean_values), np.std(mean_values))

    n_blocks = len(results)
    x = np.arange(n_blocks)
    y = np.array([score for _, score in results]) * 100
    xticklabels = [extract_trial_day(block_id) for block_id, _ in results]
    u, major_tick_pos = np.unique(xticklabels, return_index=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, '-', color='black')
    ax.scatter(x, y, color='black', **MARKER_PARAMS)

    minor_tick_pos = [i for i in x if i not in major_tick_pos]
    ax.set_xticks(major_tick_pos, labels=u)
    ax.set_xticks(minor_tick_pos, minor=True)
    ax.set_yticks([float(f'{i:.1f}') for i in np.arange(0, 1.01, 0.1)*100])
    ax.tick_params(which='major', length=12, width=1.5, labelsize='x-large')
    ax.tick_params(which='minor', length=6, width=1.5)

    ax.spines[['top', 'right']].set_visible(False)
    ax.axhline(100, color='black', linestyle=':')
    ax.set_xlabel('Trial day', fontsize='xx-large')
    ax.set_ylabel('Successrate (%)', fontsize='xx-large')
    fig.tight_layout()
    fig.legend(loc='lower right', frameon=False)
    fig.savefig(savepath/'successrate.svg')

def main(path_data, blocks_to_include):
    '''
    blocks_to_include: [str]
        in format: yyyymmdd_blocknum
    '''
    static_decoder_blocks = [f'td198_{i}' for i in np.arange(2, 10)] + [f'td548_{i}' for i in np.arange(2, 10)] + ['td197_2', 'td197_3', 'td197_4', 'td197_5', 'td197_7', 'td197_8']

    savepath = Path('./figure_output/metrics_multiblock')
    savepath.mkdir(parents=True, exist_ok=True)

    session_names = []
    for session in blocks_to_include:
        if len(session) > 1:
            # Check for multiple session days
            session_days = set([extract_trial_day(day) for day in session])
            session_names.append(f"Trial day {'-'.join(map(str, session_days))}")
        else:
            session_names.append(session[0])

    sessions = []
    for session in blocks_to_include:
        blocks = loading.load_block_metrics_from_json(session, Path('./figure_output/individual_blocks'))

        # Exclude first 3 trials (at most 3 minutes), because rapid-calibration
        # produces non-natural behavior.
        for block_id, v in blocks.items():

            if block_id in static_decoder_blocks:
                 continue

            blocks[block_id] = blocks[block_id][3:]

        sessions.append(blocks)

    plot_speed_vs_accuracy(sessions, savepath, session_names)

    plot_successrate(sessions, savepath)
    plot_angle_error(sessions, savepath)
    plot_teph(sessions, savepath)
    plot_acquisition_time(sessions, savepath)

    for session_name, session in zip(session_names, sessions):
        print_session_metrics(session_name, session, savepath)

    return

if __name__=='__main__':
    path_data = Path(r'../online_data')

    td23 = [f'td23_{i}' for i in [7, 8, 11, 12, 13]]
    td197 = [f'td197_{i}' for i in np.arange(1, 9)]
    td198 = [f'td198_{i}' for i in np.arange(1, 10)]
    td548 = [f'td548_{i}' for i in np.arange(1, 10)]

    control_1 = [f'control_1_{i}' for i in range(20)]
    control_2 = [f'control_2_{i}' for i in range(20)]
    control_3 = [f'control_3_{i}' for i in range(20)]

    to_include_list = [td23, td197, td198, td548]
    
    main(path_data, to_include_list)


    print('done')
