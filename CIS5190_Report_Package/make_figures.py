
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--trial3',type=Path,default=Path('metrics.json'))
p.add_argument('--trial4',type=Path,default=Path('metrics_trial4.json'))
p.add_argument('--leaderboard',type=Path,default=Path('leaderboard_scores.csv'))
a=p.parse_args()
out=Path(__file__).resolve().parent
leaderboard=list(csv.DictReader(a.leaderboard.open()))
t3=json.loads(a.trial3.read_text());t4=json.loads(a.trial4.read_text())

fig,ax=plt.subplots(figsize=(7.3,3.7))
x=np.arange(len(leaderboard)); y=[float(r['leaderboard_accuracy_percent']) for r in leaderboard]
ax.plot(x,y,'-o',linewidth=2,markersize=7)
ax.set_xticks(x,[r['model'] for r in leaderboard]);ax.set_ylim(72,88)
ax.set_ylabel('Hidden leaderboard accuracy (%)');ax.grid(axis='y',alpha=.3)
for xx,yy in zip(x,y):ax.annotate(f'{yy:.3f}%' if yy==81.875 else f'{yy:.2f}%',(xx,yy),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
fig.tight_layout()
fig.savefig(out/'leaderboard_accuracy.pdf',bbox_inches='tight')
fig.savefig(out/'leaderboard_accuracy.png',dpi=240,bbox_inches='tight')
plt.close(fig)

names=['Original NB-LR','+ 642 scraped links','Tuned smoothing']
acc=[t3['experiments'][0]['validation_accuracy']*100,t3['experiments'][1]['validation_accuracy']*100,t4['candidate_validation']*100]
fig,ax=plt.subplots(figsize=(7.3,3.55));bars=ax.bar(names,acc)
ax.set_ylabel('Local validation accuracy (%)');ax.set_ylim(78,83.5);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
for bar,val in zip(bars,acc):ax.text(bar.get_x()+bar.get_width()/2,val+.1,f'{val:.3f}%',ha='center',fontsize=9)
fig.tight_layout();fig.savefig(out/'validation_ablation.pdf',bbox_inches='tight');fig.savefig(out/'validation_ablation.png',dpi=240,bbox_inches='tight');plt.close(fig)

cs=[0.03,0.1,0.3];ss=[0.1,1.0,10.0]
mat=np.array([[next(r['cv_accuracy'] for r in t4['cv'] if r['C']==c and r['smoothing']==s)*100 for s in ss] for c in cs])
fig,ax=plt.subplots(figsize=(6.7,3.65));im=ax.imshow(mat,aspect='auto')
ax.set_xticks(range(3),['0.1','1','10']);ax.set_yticks(range(3),['0.03','0.1','0.3'])
ax.set_xlabel('Naive Bayes smoothing');ax.set_ylabel('Logistic regression C')
for i in range(3):
 for j in range(3):ax.text(j,i,f'{mat[i,j]:.2f}%',ha='center',va='center',color=('black' if mat[i,j]>78.5 else 'white'),fontsize=10)
fig.colorbar(im,ax=ax,label='3-fold CV accuracy (%)');fig.tight_layout()
fig.savefig(out/'cv_grid.pdf',bbox_inches='tight');fig.savefig(out/'cv_grid.png',dpi=240,bbox_inches='tight');plt.close(fig)
print('Generated 3 figures in',out)
