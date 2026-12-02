"""Create presentation figures from saved real-data basis results.

Run: MPLCONFIGDIR=/private/tmp/grainspread-mpl .venv/bin/python plot_basis_findings.py
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

directory = Path('outputs/basis')
manifest = json.loads((directory / 'run_manifest.json').read_text())
if manifest['status'] != 'complete':
    raise RuntimeError('The latest basis run is not complete; do not plot stale results.')
models = pd.read_csv(directory / 'models.csv')
models = models.loc[models.status.eq('estimated')]
out = directory / 'figures'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold'})
colors = {'Illinois_Corn': '#2674a6', 'Illinois_Soybeans': '#bd6e25'}
names = {'Illinois_Corn': 'Corn', 'Illinois_Soybeans': 'Soybeans'}
fig, axes = plt.subplots(1, 2, figsize=(15, 6.7), gridspec_kw={'width_ratios': [1.2, 1]})
association = models.loc[models.test.eq('association')].sort_values(['target','lead_weeks'])
ys = np.arange(len(association))
labels = []
for y, row in zip(ys, association.itertuples()):
    # USD/bushel per USD/short ton -> cents/bushel for a $10/ton increase.
    coef, lo, hi = np.array([row.beta, row.ci95_low, row.ci95_high]) * 1000
    axes[0].errorbar(coef, y, xerr=[[coef-lo], [hi-coef]], fmt='o', capsize=5,
                     color=colors[row.target], markersize=7, linewidth=2)
    timing = 'same week' if row.lead_weeks == 0 else f'freight {row.lead_weeks} weeks earlier'
    labels.append(f'{names[row.target]}: {timing}')
    axes[0].annotate(f'{coef:+.1f}', (coef,y), xytext=(0,11), textcoords='offset points',
                     ha='center', fontsize=10, color=colors[row.target])
axes[0].set_yticks(ys, labels)
axes[0].set_ylim(len(ys)-.5, -.7)
axes[0].axvline(0, color='#555555', linewidth=1)
axes[0].set_xlabel('Basis change (cents/bushel) per $10/short-ton freight increase')
axes[0].set_title('A. Same-week association; little clear lead signal', loc='left', pad=22, fontsize=12)
axes[0].grid(axis='x', alpha=.2)

holdout = models.loc[models.test.eq('holdout')].sort_values(['target','lead_weeks'])
values = holdout.incremental_test_r2.to_numpy() * 100
labels = [f'{names[r.target]}: {r.lead_weeks}-week lag' for r in holdout.itertuples()]
axes[1].barh(np.arange(len(holdout)), values,
              color=[colors[t] for t in holdout.target], height=.55)
axes[1].set_yticks(np.arange(len(holdout)), labels)
axes[1].invert_yaxis()
axes[1].axvline(0, color='#555555', linewidth=1)
axes[1].set_xlim(-.75,.75)
axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
for y,v in enumerate(values):
    axes[1].text(v + (.025 if v >= 0 else -.025), y, f'{v:+.2f}%',
                 va='center',ha='left' if v>=0 else 'right',fontsize=10)
axes[1].set_xlabel('Reduction in holdout squared forecast error vs. baseline\nPositive = better; negative = worse')
axes[1].set_title('B. Freight adds negligible forecast value', loc='left', pad=22, fontsize=12)
axes[1].grid(axis='x',alpha=.2)
fig.suptitle('Illinois cash basis and barge freight: association versus prediction',
              x=.02,ha='left',fontsize=16,fontweight='bold',y=.98)
fig.text(.02,.035,
         'A: OLS controls for month and prior basis change; bars are 95% Newey–West intervals (not multiplicity-adjusted).\n'
         'Only same-week effects pass the 5% multiple-test screen. B: chronological holdout from May 27, 2022; assumed publication buffers.\n'
         'USDA observations from 2012; last usable corn basis October 2026, soybeans August 2026. Association does not establish causality.',
         fontsize=9,color='#444444',va='bottom')
fig.tight_layout(rect=[0,.16,1,.93],w_pad=3)
for ext in ['png','pdf']:
    path=out / f'basis_association_and_prediction.{ext}'
    fig.savefig(path,dpi=200,bbox_inches='tight',facecolor='white')
    print(path)
plt.close(fig)
