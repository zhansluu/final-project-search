#!/usr/bin/env python3
import argparse
from pathlib import Path
import resource


def main():
    parser = argparse.ArgumentParser(description="VK MARCO BGE reranking")
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--submission_file", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    import time
    import numpy as np
    import pandas as pd
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    start = time.monotonic()
    assert torch.cuda.is_available(), 'Включи GPU в настройках ноутбука'
    root = args.data_dir
    objects = pd.read_csv(root / 'objects.csv', dtype=str)
    assert len(objects) == 63546 and objects.ObjectId.is_unique
    assert objects.QueryId.nunique() == 2000
    print(f'{len(objects):,} пар, GPU: {torch.cuda.device_count()}')

    queries = {}
    with (root / 'vkmarco-doceval-queries.tsv').open(encoding='utf-8') as f:
        for line in f:
            qid, text = line.rstrip('\r\n').split('\t', 1)
            queries[qid] = text
    needed = {s.encode() for s in objects.DocumentId}
    documents = {}
    with (root / 'vkmarco-docs.tsv').open('rb') as f:
        for line in f:
            did, _, rest = line.partition(b'\t')
            if did in needed:
                fields = rest.decode('utf-8', 'replace').rstrip('\r\n').split('\t')
                fields += [''] * max(0, 3-len(fields))
                body = ' '.join(fields[2:])
                documents[did.decode()] = fields[1] + '\n' + body[:1500]
                needed.remove(did)
                if not needed:
                    break
    assert not needed, f'Отсутствуют документы: {len(needed)}'
    qs = objects.QueryId.map(queries)
    ds = objects.DocumentId.map(documents)
    assert qs.notna().all() and ds.notna().all()
    print(f'Найдено документов: {len(documents):,}')

    checkpoint = 'BAAI/bge-reranker-v2-m3'
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, torch_dtype=torch.float16).cuda().eval()
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    batch = 64 if torch.cuda.device_count() >= 2 else 32
    order = np.argsort(ds.str.len().to_numpy(), kind='stable')
    scores = np.full(len(objects), np.nan, np.float32)
    with torch.inference_mode():
        for offset in tqdm(range(0, len(order), batch), desc='BGE'):
            idx = order[offset:offset+batch]
            enc = tok(qs.iloc[idx].tolist(), ds.iloc[idx].tolist(), padding=True,
                      truncation='longest_first', max_length=256, return_tensors='pt').to('cuda')
            scores[idx] = net(**enc, return_dict=False)[0].flatten().float().cpu().numpy()

    assert np.isfinite(scores).all()
    out = args.submission_file
    submission = objects[['ObjectId']].assign(Score=scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.tmp')
    submission.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f'{out} · {len(submission):,} строк · {(time.monotonic()-start)/60:.1f} мин')
    print(submission.head())
    print('Peak RSS (Linux, GiB):', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    for i in range(torch.cuda.device_count()):
        print(f'GPU {i} peak allocated (GiB): {torch.cuda.max_memory_allocated(i)/2**30:.2f}')


if __name__ == '__main__':
    main()
