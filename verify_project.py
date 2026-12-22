"""Meaningful integrity checks across data, trained models and exported metrics."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score
from src.core import Predictor,normalize,TextCNN,encode

R=Path(__file__).resolve().parent
def main():
    audit=json.loads((R/'results/data_audit.json').read_text(encoding='utf-8'))
    data={n:pd.read_csv(R/f'data/{n}.csv') for n in ('train','validation','test')}
    for name,frame in data.items():
        assert hashlib.sha256((R/f'data/{name}.csv').read_bytes()).hexdigest()==audit['splits'][name]['sha256']
        assert frame.text.map(normalize).equals(frame.clean)
        assert frame.clean.map(lambda t:hashlib.sha256(t.encode()).hexdigest()).equals(frame.text_id)
        assert len(frame)==audit['splits'][name]['rows']
    assert not set(data['train'].text_id)&set(data['validation'].text_id)
    assert not set(data['train'].text_id)&set(data['test'].text_id)
    assert not set(data['validation'].text_id)&set(data['test'].text_id)
    assert normalize("I can't say it isn't good.")=='i can not say it is not good'
    pred=pd.read_csv(R/'results/test_predictions.csv');table=pd.read_csv(R/'results/model_comparison.csv')
    assert pred.source_row.equals(data['test'].source_row) and pred.label.equals(data['test'].label)
    for row in table.to_dict('records'):
        label=pred[row['model']+'_pred'];proba=pred[row['model']+'_score']
        assert np.isfinite(proba).all() and proba.between(0,1).all()
        assert np.array_equal(label,(proba>=.5).astype(int))
        assert abs(f1_score(pred.label,label,average='macro')-row['macro_f1'])<1e-12
        assert abs(accuracy_score(pred.label,label)-row['accuracy'])<1e-12
    p=Predictor();sample=pred.sample(64,random_state=2026)
    inference_errors={}
    meta=p.meta
    for model,column in [('lr','lr'),('nb','nb'),('textcnn',f"textcnn_seed{meta['selected_cnn_seed']}")]:
        reloaded=np.array([x['positive_score'] for x in p.predict(sample.text.tolist(),model)])
        error=float(np.max(np.abs(reloaded-sample[column+'_score'].to_numpy())))
        assert error<2e-5,(model,error)
        inference_errors[model]=error
    demo=pd.read_csv(R/'data/demo_reviews.csv').text.tolist()
    results={name:p.predict(demo,name) for name in ('nb','lr','textcnn')}
    for text in demo:
        exp=p.explain(text);score=p.predict([text],'lr')[0]['positive_score']
        assert abs(1/(1+np.exp(-exp['log_odds']))-score)<1e-6
    for text in ['', '   ', '你好世界', '12345']:
        try:p.predict([text]);raise AssertionError('invalid input accepted')
        except ValueError:pass
    try:p.predict(demo,'invalid');raise AssertionError('invalid model accepted')
    except ValueError:pass
    # Additional right padding must not alter the sequence's CNN prediction.
    a=torch.from_numpy(encode([demo[0]],p.vocab,64));b=torch.from_numpy(encode([demo[0]],p.vocab,256))
    with torch.inference_mode():assert torch.allclose(p.cnn(a),p.cnn(b),atol=1e-5)
    save={'passed':True,'test_rows':len(pred),'metrics_recomputed':len(table),
          'cross_split_overlap':0,'reload_probability_max_absolute_errors':inference_errors,
          'normalization_contract':True,'lr_log_odds_identity':True,'cnn_padding_invariance':True,
          'invalid_input_rejected':True}
    (R/'results/verification.json').write_text(json.dumps(save,ensure_ascii=False,indent=2),encoding='utf-8')
    (R/'results/demo_predictions.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(save,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
