"""Publication figures generated directly from recorded experimental outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
R=Path(__file__).resolve().parent
F=R/'results/figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':180})
summary=json.loads((R/'results/summary.json').read_text(encoding='utf-8'))
comparison=pd.read_csv(R/'results/model_comparison.csv').set_index('model')
names=['nb','lr',summary['selected_cnn']];labels=['TF-IDF + NB','TF-IDF + LR','GloVe + TextCNN']
colors=['#9bb9aa','#246c55','#d09c56']
def save(name):plt.tight_layout();plt.savefig(F/name,bbox_inches='tight');plt.close()

fig,ax=plt.subplots(figsize=(8.5,4.2));x=np.arange(3);w=.34
for shift,metric,color in [(-w/2,'accuracy','#307a5c'),(w/2,'macro_f1','#bd9458')]:
    vals=comparison.loc[names,metric].to_numpy()*100;b=ax.bar(x+shift,vals,w,label='Accuracy' if metric=='accuracy' else 'Macro-F1',color=color)
    ax.bar_label(b,fmt='%.2f',fontsize=10,padding=3)
ax.set_xticks(x,labels);ax.set_ylim(0,103);ax.set_ylabel('测试集指标 / %');ax.legend(frameon=False,loc='lower right');ax.grid(axis='y',alpha=.15);save('model_comparison.png')

fig,axes=plt.subplots(1,2,figsize=(9.2,3.7))
for seed in [42,52,62]:
    h=pd.read_csv(R/f'results/history_seed{seed}.csv')
    axes[0].plot(h.epoch,h.train_loss,label=f'Train / {seed}',alpha=.75)
    axes[0].plot(h.epoch,h.validation_loss,'--',label=f'Val / {seed}',alpha=.75)
    axes[1].plot(h.epoch,h.validation_macro_f1*100,marker='.',label=f'Seed {seed}')
axes[0].set(xlabel='Epoch',ylabel='Binary cross-entropy');axes[0].legend(fontsize=7,frameon=False,ncol=2)
axes[1].set(xlabel='Epoch',ylabel='Validation Macro-F1 / %');axes[1].legend(frameon=False,fontsize=8)
for ax in axes:ax.grid(alpha=.15)
save('training_curves.png')

pred=pd.read_csv(R/'results/test_predictions.csv')
fig,axes=plt.subplots(1,3,figsize=(10,3.5))
for ax,name,label in zip(axes,names,labels):
    cm=confusion_matrix(pred.label,pred[name+'_pred']);ax.imshow(cm,cmap='Greens');ax.set_title(label,fontsize=10)
    for i in range(2):
        for j in range(2):ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()*.55 else '#173e2d')
    ax.set_xticks([0,1],['负面','正面']);ax.set_yticks([0,1],['负面','正面']);ax.set_xlabel('预测标签')
axes[0].set_ylabel('真实标签');save('confusion_matrices.png')

search=pd.read_csv(R/'results/validation_search.csv');best=search.sort_values('validation_macro_f1',ascending=False).drop_duplicates('name').set_index('name')
variants=['lr_unigram','lr','lr_stop_all','lr_stop_keep_negation'];vl=['仅一元词','一元+二元词\n不删停用词','删常规停用词','删停用词\n保留否定词']
fig,ax=plt.subplots(figsize=(8,4));v=best.loc[variants,'validation_macro_f1']*100;b=ax.bar(vl,v,color=['#afc9bb','#246c55','#bf9670','#74998d']);ax.bar_label(b,fmt='%.2f',padding=3);ax.set_ylim(max(0,v.min()-5),min(100,v.max()+3));ax.set_ylabel('验证集 Macro-F1 / %');ax.grid(axis='y',alpha=.15);save('ablation.png')

lc=pd.read_csv(R/'results/learning_curve.csv');fig,ax=plt.subplots(figsize=(7.5,3.6));ax.plot(lc.train_size,lc.validation_macro_f1*100,'o-',color='#246c55')
for _,r in lc.iterrows():ax.annotate(f'{r.validation_macro_f1*100:.2f}',(r.train_size,r.validation_macro_f1*100),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
ax.set(xlabel='训练样本数量',ylabel='验证集 Macro-F1 / %');ax.set_xticks(lc.train_size);ax.margins(y=.25);ax.grid(alpha=.15);save('learning_curve.png')

data=pd.read_csv(R/'data/train.csv');lengths=data.clean.str.split().str.len();fig,axes=plt.subplots(1,2,figsize=(8.5,3.5))
axes[0].bar(['负面','正面'],data.label.value_counts().sort_index().values,color=['#c99977','#4a8b6e']);axes[0].set_ylabel('训练样本数量')
axes[1].hist(np.minimum(lengths,800),bins=40,color='#5c9279');axes[1].axvline(256,color='#af6649',linestyle='--',label='TextCNN 截断 256');axes[1].set(xlabel='清洗后词数（800以上合并）',ylabel='评论数量');axes[1].legend(frameon=False,fontsize=8);save('data_distribution.png')

sl=pd.read_csv(R/'results/slice_metrics.csv');groups=['tokens_le_50','tokens_51_256','tokens_gt_256'];fig,ax=plt.subplots(figsize=(7.5,3.6));xx=np.arange(3)
for offset,name,label,color in [(-.17,'lr','TF-IDF + LR','#246c55'),(.17,summary['selected_cnn'],'TextCNN','#bf965f')]:
    vv=sl[sl.model==name].set_index('slice').loc[groups,'macro_f1'].to_numpy()*100;b=ax.bar(xx+offset,vv,.34,label=label,color=color);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
ax.set_xticks(xx,['≤50词','51~256词','>256词']);ax.set_ylim(0,103);ax.set_ylabel('测试集 Macro-F1 / %');ax.legend(frameon=False,loc='lower right');save('length_slices.png')

from src.core import Predictor
predictor=Predictor();demo='The restaurant was clean and the staff were nice, but the food was cold and overpriced.'
exp=predictor.explain(demo);terms=exp['items'][::-1];fig,ax=plt.subplots(figsize=(8,4.3));ax.barh([t['term'] for t in terms],[t['contribution'] for t in terms],color=['#307b5d' if t['contribution']>=0 else '#bb795b' for t in terms]);ax.axvline(0,color='#aaa',linewidth=.7);ax.set_xlabel('对正面类别 log-odds 的贡献');save('lr_explanation.png')
print('FIGURES',len(list(F.glob('*.png'))))
