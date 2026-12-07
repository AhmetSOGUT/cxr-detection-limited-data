import matplotlib.pyplot as plt

fr = {  # (oran, mAP50, mAP50-95)
 'Baseline':  [(25,.274,.128),(50,.295,.148),(75,.318,.156),(100,.342,.161)],
 'Optimized': [(25,.257,.124),(50,.315,.149),(75,.318,.160),(100,.364,.178)],
 'CBAM':      [(25,.273,.131),(50,.299,.153),(75,.324,.164),(100,.350,.177)],
 'SimAM':     [(25,.270,.130),(50,.305,.154),(75,.320,.166),(100,.347,.165)],
}
mk = {'Baseline': 'o', 'Optimized': 's', 'CBAM': '^', 'SimAM': 'D'}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for m, v in fr.items():
    x = [a[0] for a in v]
    ax[0].plot(x, [a[1] for a in v], marker=mk[m], label=m)
    ax[1].plot(x, [a[2] for a in v], marker=mk[m], label=m)
for a, t in zip(ax, ['mAP50', 'mAP50-95']):
    a.set_xticks([25, 50, 75, 100]); a.set_xlabel('Training data ratio (%)'); a.set_ylabel(t)
    a.set_title(f'Training data ratio vs {t}'); a.grid(alpha=0.3); a.legend()
plt.tight_layout(); plt.savefig('figure_A_data_ratio.png', dpi=300); plt.show()