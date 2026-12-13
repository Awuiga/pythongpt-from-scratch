"""Rebuild the nine PythonGPT figures from the saved reports."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


reports = Path(sys.argv[1]) / 'reports'
output = reports / 'plots'
output.mkdir(exist_ok=True)


def read_json(name):
    return json.loads((reports / name).read_text(encoding='utf-8-sig'))


def history(model):
    with (reports / f'history_{model}.csv').open(
        encoding='utf-8-sig', newline=''
    ) as file:
        rows = [
            (int(row['step']), float(row['loss']), float(row['lr']))
            for row in csv.DictReader(file)
        ]
    values = np.array(rows)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite training history for {model}')
    return values.T


benchmark = read_json('benchmark.json')
metrics = read_json('metrics.json')
samples = read_json('generation.json')['summary_by_architecture']
variants = benchmark['variants']
settings = benchmark['settings']
device = benchmark['environment']['device'].replace('NVIDIA GeForce ', '')
shape = ' × '.join(map(str, settings['input_shape']))
hardware = f'{device}  ·  {settings["precision"]}  ·  {shape} tokens'
models = ('absolute', 'rope')
labels = ('Absolute', 'RoPE')
blue, teal, amber = '#315C9B', '#087E83', '#C26726'
ink, muted, grid = '#172842', '#465D73', '#DFE7EF'
colors = [blue, teal]
plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'text.color': ink,
        'xtick.color': ink,
        'ytick.color': ink,
        'axes.labelcolor': ink,
        'axes.edgecolor': '#BCCBD5',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'xtick.major.pad': 7,
        'ytick.major.pad': 7,
        'axes.labelpad': 9,
        'savefig.facecolor': 'white',
    }
)


def figure(title, subtitle, horizontal=False):
    fig, ax = plt.subplots(figsize=(10.5, 4.25 if horizontal else 5.6))
    fig.subplots_adjust(
        left=0.185 if horizontal else 0.105,
        right=0.95,
        top=0.67 if horizontal else 0.725,
        bottom=0.20 if horizontal else 0.16,
    )
    fig.text(0.055, 0.94, title, size=19, weight='bold', va='top')
    fig.text(
        0.055,
        0.835 if horizontal else 0.86,
        subtitle,
        size=10.5,
        va='top',
        color=muted,
    )
    ax.grid(axis='x' if horizontal else 'y', color=grid)
    return fig, ax


def save(fig, name):
    fig.savefig(output / f'{name}.png', dpi=180)
    plt.close(fig)


def grouped(name, title, subtitle, groups, rows, unit, value_format):
    fig, ax = figure(title, subtitle)
    count = len(rows)
    width = 0.68 / count
    centers = np.arange(len(groups))
    maximum = max(max(row[2]) for row in rows)
    for index, (label, color, values) in enumerate(rows):
        x = centers + (index - (count - 1) / 2) * width
        bars = ax.bar(x, values, width=0.90 * width, color=color, label=label)
        ax.bar_label(
            bars,
            labels=[format(v, value_format) for v in values],
            padding=5,
            fontsize=11,
            weight='bold',
        )
    ax.set_xticks(centers, groups)
    ax.set(
        ylabel=unit,
        ylim=(0, (maximum or 1) * 1.21),
        xlim=(-0.51, len(groups) - 0.49),
    )
    ax.legend(
        loc='lower left',
        bbox_to_anchor=(0, 1.01),
        frameon=False,
        ncol=count,
        borderaxespad=0,
        handlelength=1.5,
    )
    save(fig, name)


def horizontal(name, title, subtitle, values, annotations, unit):
    fig, ax = figure(title, subtitle, horizontal=True)
    bars = ax.barh([1, 0], values, height=0.49, color=colors)
    ax.bar_label(bars, labels=annotations, padding=8, weight='bold')
    ax.set_yticks([1, 0], labels)
    ax.set(xlabel=unit, ylim=(-0.5, 1.5), xlim=(0, (max(values) or 1) * 1.27))
    save(fig, name)


steps, loss_a, rates = history('absolute')
other_steps, loss_b, other_rates = history('rope')
if not (
    np.array_equal(steps, other_steps)
    and np.array_equal(steps, np.arange(1, len(steps) + 1))
    and np.array_equal(rates, other_rates)
):
    raise ValueError('Training steps or LR schedules differ')

window = 100
fig, ax = figure(
    'Training loss',
    f'Faint lines show individual batches. Solid lines show the trailing '
    f'{window}-step mean. Both runs use SDPA.',
)
for losses, color in zip([loss_a, loss_b], colors):
    ax.plot(steps, losses, color=color, alpha=0.14, linewidth=0.65)
for label, losses, color in zip(labels, [loss_a, loss_b], colors):
    smooth = np.convolve(losses, np.ones(window) / window, mode='valid')
    ax.plot(
        steps[window - 1 :],
        smooth,
        color=color,
        linewidth=2,
        label=f'{label}   {smooth[-1]:.4f} final mean',
    )
ax.set(
    xlabel='Training step',
    ylabel='Cross-entropy (nats per token)',
    xlim=(0, steps[-1]),
)
ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
ax.legend(
    loc='lower left',
    bbox_to_anchor=(0, 1.01),
    ncol=2,
    frameon=False,
    borderaxespad=0,
)
save(fig, 'training_loss')

peak = int(np.argmax(rates))
fig, ax = figure(
    'Learning rate schedule',
    f'Absolute and RoPE use the same {steps[peak]:,.0f}-step warmup '
    'and cosine decay.',
)
fig.subplots_adjust(left=0.135)
ax.plot(steps, rates, color=teal, linewidth=2.8)
ax.axvline(steps[peak], linestyle='--', linewidth=1.1, color=blue)
for index, offset, side in [(peak, 10, 'left'), (-1, -6, 'right')]:
    x, y = steps[index], rates[index]
    ax.scatter(x, y, color=blue, s=35, zorder=3, clip_on=False)
    ax.annotate(
        f'{y:.5f} at step {x:,.0f}',
        (x, y),
        xytext=(offset, 8 if index == peak else 39),
        textcoords='offset points',
        ha=side,
        weight='bold',
        color=blue,
    )
ax.set(
    xlabel='Training step',
    ylabel='Learning rate',
    xlim=(0, steps[-1]),
    ylim=(0, (rates.max() or 1) * 1.2),
)
ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.5f}'))
save(fig, 'learning_rate')

grouped(
    'loss',
    'Validation and test loss',
    f'Final checkpoints at step {steps[-1]:,.0f}  ·  '
    'Token-weighted mean over complete windows',
    ['Validation', 'Test'],
    [
        (label, color, [metrics[m]['val_loss'], metrics[m]['test_loss']])
        for m, label, color in zip(models, labels, colors)
    ],
    'Cross-entropy (nats per token)',
    '.4f',
)

values = [metrics[m]['perplexity'] for m in models]
horizontal(
    'perplexity',
    'Test perplexity',
    'Exponent of the mean test loss  ·  Same BPE vocabulary and test tokens',
    values,
    [f'{v:.4f}' for v in values],
    'Perplexity',
)

for name, title, key, label, color in [
    (
        'attention',
        'Manual attention vs. SDPA with RoPE',
        'manual_rope',
        'Manual + RoPE',
        amber,
    ),
    (
        'positions',
        'Absolute vs. rotary positions with SDPA',
        'sdpa_absolute',
        'SDPA + Absolute',
        blue,
    ),
]:
    timing = [
        (
            method,
            shade,
            [variants[k]['forward_ms'], variants[k]['training_step_ms']],
        )
        for k, method, shade in [
            (key, label, color),
            ('sdpa_rope', 'SDPA + RoPE', teal),
        ]
    ]
    grouped(
        name,
        title,
        f'{hardware}  ·  '
        f'{settings["warmup_iterations"]} warmup iterations per test',
        [
            f'Forward pass ({settings["forward_iterations"]} iterations)',
            f'Training step ({settings["training_iterations"]} iterations)',
        ],
        timing,
        'Milliseconds per iteration',
        '.3f',
    )

params = benchmark['parameters']
horizontal(
    'parameters',
    'Trainable parameters',
    f'RoPE removes {params["saved"]:,} learned position parameters '
    f'({params["reduction_percent"]:.2f}%). Weight tying is off in both runs.',
    [params[m] / 1e6 for m in models],
    [f'{params[m]:,}' for m in models],
    'Parameters (millions)',
)

grouped(
    'memory',
    'Peak GPU memory allocated by PyTorch',
    f'{hardware}  ·  One model at a time after warmup',
    ['Forward pass', 'Training step'],
    [
        (
            label,
            color,
            [
                variants[k]['forward_peak_mib'],
                variants[k]['training_peak_mib'],
            ],
        )
        for k, label, color in [
            ('manual_rope', 'Manual + RoPE', amber),
            ('sdpa_rope', 'SDPA + RoPE', teal),
            ('sdpa_absolute', 'SDPA + Absolute', blue),
        ]
    ],
    'Peak allocation (MiB)',
    ',.1f',
)

fig, ax = figure(
    'Python syntax validity',
    'Share of all generations accepted by ast.parse(). '
    'Generated code was never executed.',
    horizontal=True,
)
ax.barh([1, 0], [1, 1], height=0.42, color='#EDF2F6')
for y, key, color in zip([1, 0], models, colors):
    item = samples[key]
    passed, total = item['syntax_valid'], item['total']
    fraction = passed / total
    ax.barh([y], [fraction], height=0.42, color=color)
    ax.text(
        1.025,
        y,
        f'{passed}/{total}  ({fraction:.1%})',
        ha='left',
        va='center',
        color=color,
        weight='bold',
    )
ax.set_yticks([1, 0], labels)
ax.set(ylim=(-0.50, 1.50), xlim=(0, 1.25), xlabel='Parse success rate')
ax.set_xticks(np.linspace(0, 1, 6))
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.spines['bottom'].set_bounds(0, 1)
ax.xaxis.set_label_coords(0.4, -0.22)
save(fig, 'syntax')
