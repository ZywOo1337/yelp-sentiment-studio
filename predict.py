"""Single or batch prediction and exact LR contribution inspection."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src.core import Predictor


def main():
    ap=argparse.ArgumentParser(description='Offline English Yelp sentiment classification')
    ap.add_argument('--text');ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path,default=Path('predictions.csv'))
    ap.add_argument('--model',choices=['lr','nb','textcnn'],default='lr');ap.add_argument('--explain',action='store_true')
    args=ap.parse_args();p=Predictor()
    if args.input:
        frame=pd.read_csv(args.input)
        if 'text' not in frame:ap.error('Input CSV must contain a text column.')
        if frame.text.isna().any():ap.error('Empty/NA text rows are not accepted.')
        result=p.predict(frame.text.astype(str).tolist(),args.model)
        pd.DataFrame(result).to_csv(args.output,index=False,encoding='utf-8-sig');print(f'Saved {len(result)} predictions to {args.output}')
    elif args.text:
        result=p.predict([args.text],args.model)[0]
        if args.explain:result['lr_explanation']=p.explain(args.text)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    else:ap.error('Provide --text or --input.')


if __name__=='__main__':main()
