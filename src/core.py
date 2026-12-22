"""Shared preprocessing, TextCNN and offline inference (no online API)."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
NEGATIONS = {'no', 'not', 'nor', 'never', 'neither', 'without', 'cannot'}


def normalize(text: str) -> str:
    text = html.unescape(str(text)).replace('\\n', ' ').replace('\\r', ' ')
    text = text.replace('’', "'").lower()
    text = re.sub(r"\bcan't\b", 'can not', text)
    text = re.sub(r"\bwon't\b", 'will not', text)
    text = re.sub(r"n't\b", ' not', text)
    return ' '.join(re.findall(r'[a-z]+', text))


def encode(texts, vocab, max_len=256):
    result = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in normalize(text).split()[:max_len]]
        result[i, :len(ids)] = ids
    return result


class TextCNN(nn.Module):
    """Embedding -> parallel Conv1d(3,4,5) -> masked max pool -> classifier."""
    def __init__(self, vocab_size, embedding_dim=50, filters=64, kernels=(3, 4, 5), dropout=.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim, filters, k) for k in kernels])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(filters * len(kernels), 1)

    def forward(self, x):
        embedded = self.embedding(x).transpose(1, 2)
        lengths = (x != 0).sum(1)
        pooled = []
        for conv in self.convs:
            y = torch.relu(conv(embedded))
            valid = torch.clamp(lengths - conv.kernel_size[0] + 1, min=1)
            mask = torch.arange(y.size(2), device=x.device)[None, :] >= valid[:, None]
            pooled.append(y.masked_fill(mask[:, None, :], -1e9).amax(2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)


class Predictor:
    def __init__(self, root=ROOT, device='cpu'):
        torch.set_num_threads(4)
        self.root = Path(root)
        self.device = torch.device(device)
        self.meta = json.loads((self.root / 'models/metadata.json').read_text(encoding='utf-8'))
        self.linear = {name: joblib.load(self.root / f'models/{name}.joblib') for name in ['nb', 'lr']}
        self.vocab = json.loads((self.root / 'models/vocab.json').read_text(encoding='utf-8'))
        self.cnn = TextCNN(len(self.vocab), **self.meta['cnn_architecture'])
        self.cnn.load_state_dict(torch.load(self.root / 'models/textcnn.pt', map_location='cpu', weights_only=True))
        self.cnn.to(self.device).eval()

    def predict(self, texts, model='lr'):
        if model not in ('lr', 'nb', 'textcnn'):
            raise ValueError('model must be lr, nb or textcnn')
        if any(not normalize(t) for t in texts):
            raise ValueError('请输入包含英文字母的英文评论；空文本或纯中文不适用本模型。')
        if model == 'textcnn':
            values = []
            with torch.inference_mode():
                for i in range(0, len(texts), 128):
                    x = torch.from_numpy(encode(texts[i:i+128], self.vocab, self.meta['max_len'])).to(self.device)
                    values.extend(torch.sigmoid(self.cnn(x)).cpu().tolist())
            probs = np.asarray(values)
        else:
            probs = self.linear[model].predict_proba([normalize(t) for t in texts])[:, 1]
        return [{'text': text, 'label': int(p >= .5), 'sentiment': '正面' if p >= .5 else '负面',
                 'positive_score': float(p), 'model': model,
                 'truncated': model == 'textcnn' and len(normalize(text).split()) > self.meta['max_len']}
                for text, p in zip(texts, probs)]

    def explain(self, text, top_k=10):
        """Exact additive log-odds contributions for the LR model only."""
        pipeline = self.linear['lr']
        vectorizer, classifier = pipeline.named_steps['tfidf'], pipeline.named_steps['clf']
        x = vectorizer.transform([normalize(text)])
        contribution = x.data * classifier.coef_[0, x.indices]
        names = vectorizer.get_feature_names_out()
        order = np.argsort(-np.abs(contribution))[:top_k]
        items = [{'term': str(names[x.indices[j]]), 'contribution': float(contribution[j])} for j in order]
        return {'items': items, 'intercept': float(classifier.intercept_[0]),
                'log_odds': float(contribution.sum() + classifier.intercept_[0]),
                'all_contributions_sum': float(contribution.sum()),
                'note': '解释仅针对逻辑回归；贡献之和加截距等于其正面类别的 log-odds。模型分数未经校准。'}
