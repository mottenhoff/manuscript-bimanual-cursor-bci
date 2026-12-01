import pickle
import types
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.io import loadmat
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.decomposition import PCA

from libs.maps import t18_electrode_mapping as t18
from libs.maps import colors
from libs.load_sweep import load_blocks

from libs.simnets import SIMNETS

mpl.rc_file('libs/matplotlibrc')

def rotate_frame(frame, fig, ax):
    
    ax.view_init(elev=20, azim=frame)
    return fig, 

def correct_channel_idx_for_removed_electrodes(idx, removed):
    removed = np.array(removed)

    start_idx = 0
    new_idx = idx
    to_remove = -1
    while to_remove != 0:
        to_remove = np.sum((removed > start_idx) & (removed < new_idx))
        start_idx = new_idx
        new_idx+=to_remove

    return new_idx

def remove_empty_units(units):
    cleaned_units = []
    removed_units = []
    for i, unit in enumerate(units):
        all_empty = np.all([len(trial)==0 for trial in unit])
        if ~all_empty:
            cleaned_units.append(unit)
        else:
            removed_units.append(i)

    return cleaned_units, removed_units

def apply_simnets(units, name, savepath):

    projection_args = {
        'n_components': 3,
        'perplexity': 30,
        'learning_rate': 5
    }

    units, removed_units = remove_empty_units(units)

    model = SIMNETS(st_dist='victor-purpura', 
                    unit_dist='correlation',  # NOTE: This is the correlation distance, which ranges from 0 (perfect corr) to 2 (anti correlation)
                    projection='TSNE',
                    q=10,
                    parallel=True)
    model.fit(units)  # expects a list (n_units) of list (n_trials) of list (n_spikes) of float.
    
    model.project(projection_args, projection_type='both')
    model.plot(projection_type='ssims')
    plt.savefig(savepath/f'ssims_{name}.svg')

    model.removed_units = removed_units

    model_params = {}
    for v in dir(model):
        if v[0] != '_':
            param = getattr(model, v)
            if type(param) == types.FunctionType:
                continue
            model_params[v] = param
    
    with open(savepath/f'simnets_{name}.pkl', 'wb') as f:
        pickle.dump(model_params, f)


def plot_functional_units_individual_hemisphere(model: dict, values: npt.NDArray, savepath: Path, name: str, animate: bool=True):

    hs_name = name
    normalize = lambda v, to_min, to_max: (v - min(v)) / (max(v) - min(v)) * (to_max - to_min) + to_min

    points = model['simnets_points']
    points = PCA().fit_transform(points)   # 'varimax rotation'


    # For coloring each dot by prediction
    values_2 = np.array([v for i, v in enumerate(values) if i not in model['removed_units']]) - .25
    values_2[values_2 < 0] = 0
    alpha = normalize(values_2, 0, 1)
    alpha = np.ones(alpha.shape)


    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')

    idc = np.arange(0, points.shape[0])

    ax.scatter(points[idc, 0], points[idc, 1], points[idc, 2],
               alpha=alpha[idc],
               s=50,
               color=colors.hemisphere[hs_name],
               label=f'{hs_name} hs',
               # depthshade=True  # Setting this to False is correct, but creates a bug that causes flickering markers when rotated.
               )
    fig.suptitle(name)
    fig.savefig(savepath/f'functional_units_{name}_hs.svg')

    return fig, ax
 
def plot_functional_units_by_value(model: dict, values: npt.NDArray, savepath: Path, name: str, animate: bool=True):

    normalize = lambda v, to_min, to_max: (v - min(v)) / (max(v) - min(v)) * (to_max - to_min) + to_min

    points = model['simnets_points']
    points = PCA().fit_transform(points)   # 'varimax rotation'

    values_2 = np.array([v for i, v in enumerate(values) if i not in model['removed_units']]) - .25
    values_2[values_2 < 0] = 0
    values_n = normalize(values_2, 0, 1)

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')

    for hs_name, hs in t18.hemisphere.items():

        # Correct index offset for removed units.
        units_to_remove = model['removed_units']
        n_removed_units_left_hs = np.where(np.array(units_to_remove) < t18.N_ELECTRODES_LEFT_HS)[0].size
        cutoff = t18.N_ELECTRODES_LEFT_HS - n_removed_units_left_hs
        idc = np.arange(0, cutoff) if hs_name == 'left' else np.arange(cutoff, points.shape[0])

        ax.scatter(points[idc, 0], points[idc, 1], points[idc, 2],
                   alpha=values_n[idc],
                   s=50,
                   color=colors.hemisphere[hs_name],
                   label=f'{hs_name} hs',
                   # depthshade=True  # Setting this to False is correct, but creates a bug that causes flickering markers when rotated.
                   )
    fig.suptitle(name)

    return fig, ax

def plot_functional_units_by_hemisphere(model, savepath: Path, name: str, animate: bool=True):

    points = model['simnets_points']
    points = PCA().fit_transform(points)

    # Plot functional units
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection='3d')
    for name, hs in t18.hemisphere.items():

        # Correct index offset for removed units.
        units_to_remove = model['removed_units']
        n_removed_units_left_hs = np.where(np.array(units_to_remove) < t18.N_ELECTRODES_LEFT_HS)[0].size
        cutoff = t18.N_ELECTRODES_LEFT_HS - n_removed_units_left_hs
        idc = np.arange(0, cutoff) if name == 'left' else np.arange(cutoff, points.shape[0])

        ax.scatter(points[idc, 0], points[idc, 1], points[idc, 2], color=colors.hemisphere[name], s=2, label=f'{name} hs')
    fig.legend()
    fig.suptitle(name)

    if animate:
        anim = FuncAnimation(fig, rotate_frame, fargs=(fig, ax), frames=range(0, 360, 1), interval=50, blit=False)
        anim.save(savepath/f'simnets_units_per_hemisphere_{name}.gif', writer=PillowWriter(fps=20))

    return fig, ax

def get_color_by_idx(idx: int, by: str='hemisphere', values=None) -> tuple:
    if by=='hemisphere':
        if idx < t18.N_ELECTRODES_LEFT_HS:
            return colors.hemisphere['left']
        else:
            return colors.hemisphere['right']

    elif by=='array':
        for array, elecs in t18.arrays.items():
            if idx in elecs:
                return colors.arrays[array]

    elif by=='score':
        if values is None:
            raise ValueError('provide a list to values if by==score')
        
        cmap = mpl.colormaps.get_cmap('YlOrRd')
        return cmap(values[idx])

    else:
        raise ValueError(f'Unknown coloring type <{by}>. Use <hemisphere> or <array>')

def plot_clustering_dendogram(model, values, cues, savepath, condition_name):

    # minmax values:
    values = (values - np.min(values)) / (np.max(values) - np.min(values))
        
    simnets = model['unit_sim']

    linkage = hierarchy.linkage(squareform(simnets),
                                method='ward',  # Same as gesture paper
                                optimal_ordering=True,
                                )

    fig, ax = plt.subplots(figsize=(16, 9))
    r = hierarchy.dendrogram(linkage, ax=ax)
    
    xticks = ax.xaxis.get_ticklabels()

    original_units = np.delete(np.arange(t18.N_ELECTRODES), model['removed_units'])

    new_labels = []
    for tick in xticks:
        idx = int(tick.get_text())
        new_idx = original_units[idx]
        new_labels.append(new_idx)
        tick.set_color(get_color_by_idx(new_idx, by='array', values=values))
    ax.set_xticklabels(new_labels, fontsize=10)


    fig.savefig(savepath/f'simnets_dendogram_{condition_name}.svg')

    return linkage, r, fig, ax

def plot_clusters_vs_decoding_performance(linkage, r, model, savepath, datapath, condition_name):

    decoders = {
        'effector': np.load(datapath/'decoding_scores_no move_unimanual lefthand_unimanual righthand_bimanual.npy'),
        'left_dir': np.load(datapath/'decoding_scores_no move_left hand left_left hand up_left hand right_left hand down.npy'),
        'right_dir': np.load(datapath/'decoding_scores_no move_right hand left_right hand up_right hand right_right hand down.npy'),
    }

    chance_levels = {
        'effector': datapath/'chance_levels_single_feature_no move_unimanual lefthand_unimanual righthand_bimanual.pkl',
        'left_dir': datapath/'chance_levels_single_feature_no move_left hand left_left hand up_left hand right_left hand down.pkl',
        'right_dir': datapath/'chance_levels_single_feature_no move_right hand left_right hand up_right hand right_right hand down.pkl',
    }

    map_name = {'left_dir': 'Left hand direction',
                'right_dir': 'Right hand direction',
                'effector': 'Effector',
        }

    top_n_clusters = 3 
    clusters = hierarchy.fcluster(linkage, top_n_clusters, criterion='maxclust')
    cluster_labels = np.unique(clusters)

    original_idc = np.delete(np.arange(t18.N_ELECTRODES), model['removed_units'])

    for decoder_name, decoder_values in decoders.items():

        grouped = {}
        for clabel in cluster_labels:
            c_idc = np.where(clusters == clabel)[0]
            idc = original_idc[c_idc]
            grouped[clabel] = [decoder_values[idx] for idx in idc]

        keys = sorted(grouped.keys())
        means = [np.mean(grouped[k]) for k in keys]
        
        with open(chance_levels[decoder_name], 'rb') as file:
            chance = pickle.load(file)
            chance_lvl = max(chance)

        print(decoder_name)
        for key in keys:
            n_feat = len(grouped[key])
            n_is_sig = np.sum(grouped[key] > chance_lvl)
            print(f'cluster={key}, n_features: {n_feat}, {n_is_sig=}, {n_is_sig/n_feat*100:.3f}%')

        fig, ax = plt.subplots(figsize=(4, 6))
        violin_data = [grouped[key] for key in keys]
        for i, group in enumerate(violin_data):
            violin_data[i] = [g for g in group if g >= 0]

        parts = ax.violinplot(violin_data, 
                              positions=keys, 
                              widths=0.6,
                              showextrema=False,
                              showmedians=True)

        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors.clusters[i])
            pc.set_alpha(1)
            pc.set_edgecolor('black')
            pc.set_linewidth(1)

        for partname in ('cbars', 'cmedians'):
            if partname in parts:
                vp = parts[partname]
                vp.set_edgecolor('black')
                vp.set_linewidth(1.5)

        ax.axhline(chance_lvl, linestyle=':', color='black', label='chance')

        for key in keys:
            values = grouped[key]
            x_positions = np.random.normal(key, 0.03, size=len(values))
            ax.scatter(x_positions, values, alpha=0.5, s=30, color='black', zorder=3)

            n_sig = np.sum(values>chance_lvl)
            n_vals = len(values)
            ax.text(key-.25, 0.8, f'{n_sig}/{n_vals}\n({n_sig/n_vals*100:.1f}%)', fontsize='x-large')

        ax.set_xlabel('Cluster', fontsize='x-large')
        ax.set_ylabel('Balanced accuracy', fontsize='x-large')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(decoder_name)
        ax.set_xticks(keys)
        ax.set_xticklabels(keys, fontsize='x-large')
        yticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_yticks(yticks)
        ax.set_yticklabels(map(str, yticks), fontsize='x-large')
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        fig.tight_layout()

        fig.savefig(savepath/f'simnets_clustering_vs_decoding_performance_{condition_name}_{decoder_name}.svg')

    return fig, ax

def plot_2d_cluster_units(linkage, r, model, savepath, condition_name):

    top_n_clusters = 3
    clusters = hierarchy.fcluster(linkage, top_n_clusters, criterion='maxclust')
    cluster_labels = np.unique(clusters)

    units = model['simnets_points']

    fig, ax = plt.subplots()
    ax.set_title('Simnets clusters', fontsize='xx-large')
    for ic, clabel in enumerate(cluster_labels):
        idc = np.where(clusters == clabel)
        ax.scatter(units[idc, 0], units[idc, 1], 
                   c=colors.clusters[ic],
                   label=f'Cluster {clabel}')
    ax.set_xlabel('Simnets 1', fontsize='xx-large')
    ax.set_ylabel('Simnets 2', fontsize='xx-large')
    ax.set_box_aspect(1)
    fig.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(savepath/f'simnets_2d_clustering_{condition_name}.svg')

    for label in cluster_labels:
        idc = np.where(clusters == label)[0]
        idc = [correct_channel_idx_for_removed_electrodes(idx, model['removed_units'])
               for idx in idc]
        np.save(savepath/f'cluster_{label}_idc.npy', idc)

    return

def plot_simnets(filepath_simnets, filepath_sweep, trials, cue):
    
    animate = False

    condition_name = Path(filepath_simnets).stem.split('_')[-1]  # refers to hs
    savepath = Path('figure_output/simnets/')
    savepath.mkdir(parents=True, exist_ok=True)

    filepaths_sweep = sorted(list(filepath_sweep.glob('block_*.mat')))

    cues = []
    for filepath in filepaths_sweep:
        block = loadmat(filepath)
        cues.append(block['cue'])
    cues = np.vstack(cues)

    with open(filepath_simnets, 'rb') as f:
        model = pickle.load(f)

    datapath = Path('./figure_output/single_electrode_decoding/data/')
    values = np.load(datapath/'decoding_scores_no move_unimanual lefthand_unimanual righthand_bimanual.npy')

    linkage, r, fig, ax = plot_clustering_dendogram(model, values, cues, savepath, condition_name)  # Functional units
    plot_clusters_vs_decoding_performance(linkage, r, model, savepath, datapath, condition_name)

if __name__=='__main__':

    savepath_simnets = Path('../online_data/instructed_delay_task/')

    filepath_spikes = Path('../online_data/instructed_delay_task/spiketimes/spiketrains.pkl')
    filepath_sweep = Path('../online_data/instructed_delay_task/rdb_to_mat')
    savepath = Path('./figure_output/simnets')
    savepath.mkdir(exist_ok=True, parents=True)

    filepaths = sorted(list(filepath_sweep.glob('*block*.mat')))
    trials_cue, trials_go, cues = load_blocks(filepaths)

    filepath_simnets = savepath_simnets/'simnets.pkl'

    # Set true to rerun simnets. The refitted model is written to figure_output, so online_data stays untouched.
    if False:
        with open(filepath_spikes, 'rb') as f:
            spike_trains = pickle.load(f)

        apply_simnets(spike_trains, 'all', savepath)
        filepath_simnets = savepath/'simnets_all.pkl'

    plot_simnets(filepath_simnets, filepath_sweep, trials_go, cues)
