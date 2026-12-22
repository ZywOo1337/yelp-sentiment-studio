"""Run data audit, validation-only selection, locked test evaluation and exports.

Usage: python train.py --archive ../yelp_review_polarity_csv.tar
Optional: --glove PATH (Stanford GloVe 6B 50d, not required for reproduction).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report, log_loss)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from src.core import normalize, encode, TextCNN, NEGATIONS

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
for name in ['data', 'models', 'results', 'results/figures', 'qa']:
    (ROOT/name).mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fingerprint(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def metrics(y, p):
    yhat=(np.asarray(p)>=.5).astype(int)
    pr,rc,f1,_=precision_recall_fscore_support(y,yhat,average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,yhat)),macro_precision=float(pr),
                macro_recall=float(rc),macro_f1=float(f1),log_loss=float(log_loss(y,p)),
                confusion_matrix=confusion_matrix(y,yhat).tolist(),
                per_class=classification_report(y,yhat,output_dict=True,zero_division=0))


def prepare(archive):
    started=time.perf_counter()
    audit={'archive_sha256':fingerprint(archive),'split_seed':CFG['split_seed'],
           'normalization':'HTML unescape, escaped linebreaks, lowercase, expand negation contractions, alphabetic tokens',
           'overlap_policy':'Keep official test rows unchanged. Exclude training rows sharing normalized text with any test row. Deduplicate remaining training texts before sampling. Exclude conflicting-label training groups.'}
    with tarfile.open(archive,'r:*') as tar:
        def read(name):
            f=io.TextIOWrapper(tar.extractfile('yelp_review_polarity_csv/'+name),encoding='utf-8',newline='')
            return pd.DataFrame([(i,int(row[0])-1,row[1]) for i,row in enumerate(csv.reader(f),1)],columns=['source_row','label','text'])
        test=read('test.csv'); train=read('train.csv')
        (ROOT/'data/DATASET_README.txt').write_bytes(tar.extractfile('yelp_review_polarity_csv/readme.txt').read())
    audit['original_train_rows']=len(train);audit['original_test_rows']=len(test)
    for frame in (train,test):
        frame['clean']=frame.text.map(normalize)
        frame['text_id']=frame.clean.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
    audit['test_duplicate_rows']=int(test.text_id.duplicated().sum())
    audit['empty_train_rows']=int((train.clean=='').sum());audit['empty_test_rows']=int((test.clean=='').sum())
    assert audit['empty_test_rows']==0
    overlap=train.text_id.isin(set(test.text_id))
    audit['train_rows_excluded_for_test_overlap']=int(overlap.sum())
    train=train.loc[~overlap & (train.clean!='')].copy()
    groups=train.groupby('text_id').label.nunique()
    conflicts=set(groups[groups>1].index)
    audit['conflicting_train_groups']=len(conflicts)
    audit['train_conflict_rows_removed']=int(train.text_id.isin(conflicts).sum())
    train=train.loc[~train.text_id.isin(conflicts)]
    audit['train_duplicate_rows_removed']=int(train.text_id.duplicated().sum())
    train=train.drop_duplicates('text_id')
    chosen,_=train_test_split(train,train_size=CFG['train_size']+CFG['validation_size'],
                              stratify=train.label,random_state=CFG['split_seed'])
    tr,va=train_test_split(chosen,test_size=CFG['validation_size'],stratify=chosen.label,random_state=CFG['split_seed'])
    audit['splits']={}
    for name,frame in [('train',tr),('validation',va),('test',test)]:
        frame=frame.reset_index(drop=True)
        frame.to_csv(ROOT/f'data/{name}.csv',index=False,encoding='utf-8')
        audit['splits'][name]={'rows':len(frame),'negative':int((frame.label==0).sum()),'positive':int((frame.label==1).sum()),
                               'median_tokens':float(frame.clean.str.split().str.len().median()),
                               'mean_tokens':float(frame.clean.str.split().str.len().mean()),
                               'sha256':fingerprint(ROOT/f'data/{name}.csv')}
    assert not set(tr.text_id)&set(va.text_id)
    assert not set(tr.text_id)&set(test.text_id)
    assert not set(va.text_id)&set(test.text_id)
    audit['cross_split_overlap']=0
    audit['prepare_seconds']=time.perf_counter()-started
    save_json(ROOT/'results/data_audit.json',audit)
    print('DATA',json.dumps(audit,ensure_ascii=False),flush=True)
    return tr.reset_index(drop=True),va.reset_index(drop=True),test.reset_index(drop=True),audit


def pipeline(kind='lr',ngram=(1,2),stop_words=None,C=1.,alpha=1.):
    clf=LogisticRegression(C=C,max_iter=500,solver='liblinear',random_state=42) if kind=='lr' else MultinomialNB(alpha=alpha)
    return Pipeline([('tfidf',TfidfVectorizer(max_features=CFG['max_features'],ngram_range=ngram,
                      min_df=2,sublinear_tf=True,stop_words=stop_words,dtype=np.float32)),('clf',clf)])


def fit_linear(tr,va):
    records=[];selected={};timings={};variants={}
    specifications=[('nb','nb',(1,2),None),('lr','lr',(1,2),None),
                    ('lr_unigram','lr',(1,1),None),
                    ('lr_stop_all','lr',(1,2),sorted(ENGLISH_STOP_WORDS)),
                    ('lr_stop_keep_negation','lr',(1,2),sorted(set(ENGLISH_STOP_WORDS)-NEGATIONS))]
    for name,kind,ng,sw in specifications:
        best=-1; winner=None
        for param in ([.1,1.] if kind=='nb' else [.5,1.,2.]):
            p=pipeline(kind,ng,sw,C=param,alpha=param)
            start=time.perf_counter();p.fit(tr.clean,tr.label);elapsed=time.perf_counter()-start
            val=p.predict_proba(va.clean)[:,1];m=metrics(va.label,val)
            row={'name':name,'parameter':param,'validation_macro_f1':m['macro_f1'],
                 'validation_accuracy':m['accuracy'],'fit_seconds':elapsed,'features':len(p.named_steps['tfidf'].vocabulary_)}
            records.append(row);print('LINEAR',row,flush=True)
            if m['macro_f1']>best:
                best=m['macro_f1'];winner=p;timings[name]=elapsed
        selected[name]=winner
        joblib.dump(winner,ROOT/f'models/{name}.joblib')
    pd.DataFrame(records).to_csv(ROOT/'results/validation_search.csv',index=False)
    return selected,timings


def make_vocab(tr,glove):
    counts=Counter(w for text in tr.clean for w in text.split())
    vocab={'<PAD>':0,'<UNK>':1}
    for word,count in counts.most_common(CFG['max_vocab']-2):
        if count>=2:vocab[word]=len(vocab)
    rng=np.random.default_rng(2026)
    matrix=rng.normal(0,.1,(len(vocab),CFG['embedding_dim'])).astype(np.float32);matrix[0]=0
    found=0
    if glove:
        with open(glove,encoding='utf-8') as f:
            for line in f:
                parts=line.split()
                if parts[0] in vocab and len(parts)==CFG['embedding_dim']+1:
                    matrix[vocab[parts[0]]]=np.asarray(parts[1:],np.float32);found+=1
    save_json(ROOT/'models/vocab.json',vocab)
    np.save(ROOT/'data/initial_embedding.npy',matrix)
    info={'vocab_size':len(vocab),'pretrained_found':found,'pretrained_type':'GloVe 6B 50d' if glove else 'random',
          'glove_sha256':fingerprint(glove) if glove else None,
          'train_token_coverage':sum(c for w,c in counts.items() if w in vocab)/sum(counts.values())}
    save_json(ROOT/'results/embedding_info.json',info)
    return vocab,matrix,info


def cnn_probs(model,x,batch_size=256):
    model.eval();values=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch_size):
            values.append(torch.sigmoid(model(x[i:i+batch_size].to(DEVICE))).cpu().numpy())
    return np.concatenate(values)


def fit_cnn(tr,va,vocab,matrix,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if DEVICE.type=='cuda':torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    xtr=torch.from_numpy(encode(tr.clean.tolist(),vocab,CFG['max_len']))
    xva=torch.from_numpy(encode(va.clean.tolist(),vocab,CFG['max_len']))
    ytr=torch.tensor(tr.label.to_numpy(),dtype=torch.float32)
    model=TextCNN(len(vocab),embedding_dim=CFG['embedding_dim'],filters=CFG['filters'],dropout=CFG['dropout']).to(DEVICE)
    with torch.no_grad():model.embedding.weight.copy_(torch.from_numpy(matrix).to(DEVICE))
    opt=torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'],weight_decay=1e-5)
    criterion=torch.nn.BCEWithLogitsLoss()
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(xtr,ytr),batch_size=CFG['batch_size'],shuffle=True,generator=generator,num_workers=0)
    best=-1;wait=0;history=[];start=time.perf_counter();best_epoch=0
    for epoch in range(1,CFG['epochs']+1):
        model.train();loss_sum=0
        for xb,yb in loader:
            xb=xb.to(DEVICE);yb=yb.to(DEVICE);opt.zero_grad(set_to_none=True)
            logits=model(xb);loss=criterion(logits,yb);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            loss_sum+=float(loss.detach())*len(xb)
        p=cnn_probs(model,xva);m=metrics(va.label,p)
        row={'seed':seed,'epoch':epoch,'train_loss':loss_sum/len(tr),
             'validation_loss':m['log_loss'],'validation_accuracy':m['accuracy'],
             'validation_macro_f1':m['macro_f1']}
        history.append(row);print('CNN',row,flush=True)
        if m['macro_f1']>best+1e-7:
            best=m['macro_f1'];best_epoch=epoch;wait=0
            torch.save({k:v.cpu() for k,v in model.state_dict().items()},ROOT/f'models/textcnn_seed{seed}.pt')
        else:wait+=1
        if wait>=CFG['patience']:break
    if DEVICE.type=='cuda':torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    model.load_state_dict(torch.load(ROOT/f'models/textcnn_seed{seed}.pt',weights_only=True,map_location=DEVICE))
    pd.DataFrame(history).to_csv(ROOT/f'results/history_seed{seed}.csv',index=False)
    return model,{'seed':seed,'best_epoch':best_epoch,'epochs_run':len(history),
                  'validation_macro_f1':best,'fit_seconds':elapsed,'parameters':sum(p.numel() for p in model.parameters())}


def learning_curve(tr,va):
    rows=[]
    for size in CFG['learning_curve_sizes']:
        sub=tr if size==len(tr) else train_test_split(tr,train_size=size,stratify=tr.label,random_state=2026)[0]
        p=pipeline(C=1.)
        start=time.perf_counter();p.fit(sub.clean,sub.label);elapsed=time.perf_counter()-start
        m=metrics(va.label,p.predict_proba(va.clean)[:,1])
        rows.append({'train_size':size,'validation_macro_f1':m['macro_f1'],
                     'validation_accuracy':m['accuracy'],'fit_seconds':elapsed})
    pd.DataFrame(rows).to_csv(ROOT/'results/learning_curve.csv',index=False)


def bootstrap_difference(y,p1,p2,iterations=1000):
    """Paired row bootstrap; duplicate reviews limit independence assumptions."""
    rng=np.random.default_rng(2026);d1=np.asarray(p1)>=.5;d2=np.asarray(p2)>=.5;y=np.asarray(y)
    def f1(yp,pred):
        tp=np.sum((yp==1)&pred);tn=np.sum((yp==0)&~pred);fp=np.sum((yp==0)&pred);fn=np.sum((yp==1)&~pred)
        return .5*(2*tp/max(2*tp+fp+fn,1)+2*tn/max(2*tn+fp+fn,1))
    values=[]
    for _ in range(iterations):
        idx=rng.integers(0,len(y),len(y));values.append(f1(y[idx],d1[idx])-f1(y[idx],d2[idx]))
    return {'comparison':'LR minus selected TextCNN','macro_f1_difference':float(f1(y,d1)-f1(y,d2)),
            'paired_bootstrap_95_ci':np.quantile(values,[.025,.975]).tolist(),'iterations':iterations,
            'note':'Row bootstrap on the retained official test set. It does not quantify training randomness; duplicate test rows can affect interval assumptions.'}


def evaluate(tr,va,test,selected,timings,cnn_models,cnn_records,vocab):
    # Use full FP32 for exported test probabilities so CPU/GPU reloading agrees.
    # Training still uses the recorded, fixed CUDA training configuration.
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[];predictions=test[['source_row','text_id','label','text','clean']].copy();full={};probs={}
    for name,model in selected.items():
        start=time.perf_counter();p=model.predict_proba(test.clean)[:,1];elapsed=time.perf_counter()-start
        m=metrics(test.label,p);full[name]=m;probs[name]=p
        rows.append({'model':name,**{k:v for k,v in m.items() if isinstance(v,float)},'fit_seconds':timings[name],
                     'test_seconds':elapsed,'device':'cpu'})
        predictions[name+'_score']=p;predictions[name+'_pred']=(p>=.5).astype(int)
    xt=torch.from_numpy(encode(test.clean.tolist(),vocab,CFG['max_len']))
    best_i=max(range(len(cnn_records)),key=lambda i:cnn_records[i]['validation_macro_f1'])
    for i,(model,record) in enumerate(zip(cnn_models,cnn_records)):
        if DEVICE.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();p=cnn_probs(model,xt)
        if DEVICE.type=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        name=f"textcnn_seed{record['seed']}";m=metrics(test.label,p);full[name]=m;probs[name]=p
        rows.append({'model':name,**{k:v for k,v in m.items() if isinstance(v,float)},
                     'fit_seconds':record['fit_seconds'],'test_seconds':elapsed,'device':str(DEVICE)})
        predictions[name+'_score']=p;predictions[name+'_pred']=(p>=.5).astype(int)
    best=cnn_records[best_i]
    import shutil
    shutil.copy2(ROOT/f"models/textcnn_seed{best['seed']}.pt",ROOT/'models/textcnn.pt')
    meta={'cnn_architecture':{'embedding_dim':CFG['embedding_dim'],'filters':CFG['filters'],'dropout':CFG['dropout']},
          'max_len':CFG['max_len'],'selected_cnn_seed':best['seed'],'selection_rule':'highest validation Macro-F1, never test score',
          'labels':{'0':'negative','1':'positive'},'test_inference_precision':'FP32, cuDNN and matmul TF32 disabled',
          'warning':'Scores are uncalibrated; English binary sentiment only.'}
    save_json(ROOT/'models/metadata.json',meta)
    table=pd.DataFrame(rows);table.to_csv(ROOT/'results/model_comparison.csv',index=False)
    predictions.to_csv(ROOT/'results/test_predictions.csv',index=False)
    save_json(ROOT/'results/test_metrics.json',full)
    save_json(ROOT/'results/cnn_runs.json',cnn_records)
    cnn_rows=table[table.model.str.startswith('textcnn')]
    summary={'cnn_mean_macro_f1':float(cnn_rows.macro_f1.mean()),'cnn_std_macro_f1':float(cnn_rows.macro_f1.std(ddof=1)),
             'cnn_mean_accuracy':float(cnn_rows.accuracy.mean()),'cnn_std_accuracy':float(cnn_rows.accuracy.std(ddof=1)),
             'selected_cnn':f"textcnn_seed{best['seed']}",'selected_cnn_best_epoch':best['best_epoch']}
    save_json(ROOT/'results/summary.json',summary)
    save_json(ROOT/'results/bootstrap.json',bootstrap_difference(test.label,probs['lr'],probs[summary['selected_cnn']]))
    # Slices are exploratory, pre-defined by observable text properties rather than prediction.
    lengths=test.clean.str.split().str.len();neg=test.clean.str.contains(r'\b(?:no|not|never|nor|without)\b',regex=True)
    slices={'all':np.ones(len(test),dtype=bool),'has_negation':neg,'no_negation':~neg,
            'tokens_le_50':lengths<=50,'tokens_51_256':(lengths>50)&(lengths<=256),'tokens_gt_256':lengths>256}
    slice_rows=[]
    for group,mask in slices.items():
        for name in ['lr',summary['selected_cnn']]:
            m=metrics(test.label[mask],probs[name][mask])
            slice_rows.append({'slice':group,'model':name,'n':int(np.sum(mask)),
                               'negative':int(np.sum(test.label[mask]==0)),
                               'positive':int(np.sum(test.label[mask]==1)),
                               'positive_fraction':float(test.label[mask].mean()),
                               'macro_f1':m['macro_f1'],'accuracy':m['accuracy']})
    pd.DataFrame(slice_rows).to_csv(ROOT/'results/slice_metrics.csv',index=False)
    # Sample deterministically, never cherry-pick solely for dramatic scores.
    wrong=(predictions.lr_pred!=predictions.label)
    candidates=predictions.loc[wrong].sample(min(30,int(wrong.sum())),random_state=2026)
    candidates[['source_row','label','text','lr_score','lr_pred']].to_csv(ROOT/'results/error_cases.csv',index=False)
    print('FINAL',table[['model','accuracy','macro_f1','fit_seconds']].to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,default=ROOT.parent/'yelp_review_polarity_csv.tar')
    ap.add_argument('--glove',type=Path);ap.add_argument('--reuse-data',action='store_true');args=ap.parse_args()
    started=time.perf_counter()
    env={'python':sys.version,'torch':torch.__version__,'torch_cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),
         'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'platform':platform.platform(),
         'device':str(DEVICE),'gpu':torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None,
         'KMP_DUPLICATE_LIB_OK':os.environ.get('KMP_DUPLICATE_LIB_OK'),'threads':torch.get_num_threads()}
    save_json(ROOT/'results/environment.json',env);print('ENV',env,flush=True)
    if args.reuse_data:
        tr,va,test=[pd.read_csv(ROOT/f'data/{name}.csv') for name in ['train','validation','test']]
    else:tr,va,test,_=prepare(args.archive)
    selected,timings=fit_linear(tr,va)
    learning_curve(tr,va)
    if (ROOT/'data/initial_embedding.npy').exists() and args.reuse_data:
        vocab=json.loads((ROOT/'models/vocab.json').read_text(encoding='utf-8'));matrix=np.load(ROOT/'data/initial_embedding.npy')
    else:vocab,matrix,_=make_vocab(tr,args.glove)
    models=[];records=[]
    for seed in CFG['cnn_seeds']:
        model,record=fit_cnn(tr,va,vocab,matrix,seed);models.append(model);records.append(record)
    # Freeze all selected models before using test labels to compute metrics.
    evaluate(tr,va,test,selected,timings,models,records,vocab)
    save_json(ROOT/'results/run_complete.json',{'total_seconds':time.perf_counter()-started,'config':CFG,'complete':True})
    print('COMPLETE',time.perf_counter()-started,flush=True)


if __name__=='__main__':main()
