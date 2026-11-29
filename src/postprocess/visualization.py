from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def plot_cm(cm_dict, labels, plot_title_root=None):
    assert {'acc', 'rec', 'prec'} <= set(cm_dict.keys())

    n_labels = len(labels)

    # width: grows moderately; height: grows faster with number of labels
    fig_width = max(10, 3 * (6 + n_labels * 0.2))
    fig_height = max(6, 4 + n_labels * 0.6)

    fig, axes = plt.subplots(1, 3, figsize=(fig_width, fig_height))

    # more labels → more bottom and right margin for rotated x-ticks
    wspace = min(0.6, 0.2 + n_labels * 0.015)
    bottom_margin = min(0.5, 0.1 + n_labels * 0.02)
    plt.subplots_adjust(wspace=wspace, bottom=bottom_margin, top=0.9)
    plt.tight_layout(rect=[0, bottom_margin, 1, 0.95])

    # fewer labels → larger fonts; more labels → shrink faster
    font_size = max(5, int(18 - n_labels * 0.25))

    for i, key in enumerate(['acc', 'rec', 'prec']):
        disp = ConfusionMatrixDisplay(cm_dict[key], display_labels=labels)
        disp.plot(ax=axes[i], colorbar=False)
        axes[i].set_title(f"{plot_title_root+'_' if plot_title_root else ''}{key}", fontsize=font_size+2)
        axes[i].tick_params(axis='x', labelrotation=45, labelsize=font_size)
        axes[i].tick_params(axis='y', labelsize=font_size)
        if i>=1:
            axes[i].set_yticklabels([])
            axes[i].set_ylabel('')

    return fig, axes