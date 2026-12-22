"""Local-only interactive application. Start with python app.py, open localhost."""
from __future__ import annotations
import argparse
import json
import threading
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import pandas as pd
from src.core import Predictor,ROOT

LOCK=threading.Lock()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8766);args=ap.parse_args()
    predictor=Predictor();comparison=pd.read_csv(ROOT/'results/model_comparison.csv').to_dict('records')
    summary=json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8'))
    audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
    class Handler(BaseHTTPRequestHandler):
        def send(self,body,status=200,mime='application/json; charset=utf-8'):
            if isinstance(body,(dict,list)):body=json.dumps(body,ensure_ascii=False).encode()
            elif isinstance(body,str):body=body.encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)

        def do_GET(self):
            if self.path=='/':self.send((ROOT/'ui/index.html').read_bytes(),mime='text/html; charset=utf-8')
            elif self.path=='/api/metrics':self.send({'comparison':comparison,'summary':summary,'splits':audit['splits']})
            else:self.send({'error':'Not found'},404)

        def do_POST(self):
            if self.path not in ('/api/predict','/api/batch'):return self.send({'error':'Not found'},404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=2_000_000:raise ValueError('请求过大或为空。')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict):raise ValueError('请求必须是JSON对象。')
                model=data.get('model','lr');texts=data.get('texts') if self.path.endswith('batch') else [data.get('text','')]
                if not isinstance(texts,list) or not texts or len(texts)>5000 or any(not isinstance(t,str) or len(t)>20000 for t in texts):
                    raise ValueError('请提交1~5000条英文评论，每条不超过20000字符。')
                with LOCK:
                    result=predictor.predict(texts,model)
                    if self.path.endswith('predict'):
                        return self.send({'prediction':result[0],'comparison':{n:predictor.predict(texts,n)[0] for n in ('lr','nb','textcnn')},
                                          'explanation':predictor.explain(texts[0])})
                    return self.send({'predictions':result})
            except (ValueError,TypeError,json.JSONDecodeError) as e:self.send({'error':str(e)},400)
            except Exception as e:
                print('SERVER ERROR',repr(e),flush=True);self.send({'error':'预测失败，请查看终端日志。'},500)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Yelp Sentiment Lab http://127.0.0.1:{args.port} (offline models, Ctrl+C to stop)',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
