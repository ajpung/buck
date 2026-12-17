"""Bar chart of NDA image counts by the age in each file name (no 5.5+ grouping)."""
import collections, pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent
ages = [p.stem.split('_')[3].lower() for c in ('color', 'grayscale') for p in (H.parent / 'images/squared' / c).glob('*_NDA.png')]
n = collections.Counter(float(a.replace('p', '.')) for a in ages if 'x' not in a)
xs = [i + .5 for i in range(1, int(max(n)) + 1)]
ys = [n[x] for x in xs]; total = sum(ys); old = sum(v for k, v in n.items() if k > 5.5)
assert total == sum(n.values())
print(dict(zip(xs, ys)), 'total', total, 'over 5.5:', old, 'no age yet:', len(ages) - total)
plt.rcParams['font.family'] = ['Segoe UI', 'Arial']
def draw(name, title, sub, note):
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=160); fig.patch.set_facecolor('white')
    top = max(ys) * 1.14
    ax.bar(xs, ys, width=.62, color='#2f6b45', zorder=3)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1, str(y), ha='center', va='bottom', fontsize=13, fontweight='bold' if y else 'normal', color='#18251c' if y else '#77807a')
    ax.set(xlim=(.9, xs[-1] + .6), ylim=(0, top), xticks=xs, yticks=range(0, 81, 20))
    ax.set_xlabel('Estimated age (years)', fontsize=12, color='#55605a', labelpad=8); ax.set_ylabel('Number of images', fontsize=12, color='#55605a')
    ax.tick_params(length=0, labelsize=12, colors='#55605a'); ax.grid(axis='y', color='#e6e6e0', lw=.8, zorder=0)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#b9beb8')
    b = 13; ax.plot([6.2, 6.2, 12.8, 12.8], [b - 1.5, b, b, b - 1.5], color='#77807a', lw=1.2)
    ax.text(9.5, b + 1.5, f'{old} images older than 5.5 ({old / total:.0%})', ha='center', fontsize=12.5, color='#18251c', bbox=dict(fc='white', ec='none', pad=2), zorder=4)
    fig.text(.065, .945, title, fontsize=19, fontweight='bold', color='#1e3d2a')
    fig.text(.065, .897, sub, fontsize=12.5, color='#55605a')
    fig.subplots_adjust(left=.085, right=.975, top=.86, bottom=.175)
    fig.text(.065, .025, note, fontsize=11, color='#55605a')
    fig.savefig(H / name)


dup = 'The two images at 12.5 are different crops of the same photo.'
draw('nda_age_counts.png', 'NDA images by estimated age', f'{total} images, each counted at its listed age. Nothing is grouped into 5.5+.', dup)
# Customer version: does not name the source.
draw('agemydeer_age_counts.png', 'Few of our photos show bucks older than 5.5', f'AgeMyDeer main image set: {total} trail camera images by estimated age', dup)
