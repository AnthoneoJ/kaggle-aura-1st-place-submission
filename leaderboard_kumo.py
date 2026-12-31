"""Kumo-Tabular Large scoring from the leaderboard training notebook."""
import numpy as np
import sdm
import torch

NEST = 8

def as6(p, classes):
    out = np.zeros((len(p), 6), np.float32); out[:, np.asarray(classes, int)] = p
    return out / out.sum(1, keepdims=True)

MODELS = {}
GEN_ON = {}

def kumo(size, dev, Xc, yc, Xq, seed, ebs=None):
    """Kumo-Tabular class probabilities of Xq. `seed` fixes the estimators' random column / class shuffles (per call, through
    a torch.Generator, so the two worker threads stay independent); `ebs` = estimator_batch_size (None = all at once)."""
    import pandas as pd
    if (size, dev) not in MODELS:
        MODELS[(size, dev)] = sdm.models.KumoTabular(task='classification', size=size, device=dev)
    cols = ['f%03d' % j for j in range(Xc.shape[1])]
    df = pd.DataFrame(np.vstack([Xc, Xq]).astype(np.float32), columns=cols)
    df['target'] = np.r_[yc, np.full(len(Xq), yc[0])].astype(int)
    tab = sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(df, overrides={'target': 'categorical'}), device=dev)
    nc = len(Xc)
    def call(where):
        gen = torch.Generator(dev if where == 'device' else 'cpu').manual_seed(seed)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=dev.startswith('cuda')):
            return MODELS[(size, dev)](x_context=tab[:nc].drop_columns('target'), y_context=tab[:nc, 'target'],
                                       x_query=tab[nc:].drop_columns('target'), num_estimators=NEST, estimator_batch_size=ebs,
                                       generator=gen)
    if dev not in GEN_ON:
        try:
            p = call('device'); GEN_ON[dev] = 'device'
        except RuntimeError as e:
            if 'enerator' not in str(e):
                raise
            print('generator on %s refused (%s); using a CPU generator' % (dev, str(e)[:80]), flush=True)
            p = call('cpu'); GEN_ON[dev] = 'cpu'
    else:
        p = call(GEN_ON[dev])
    d = p.to_pandas()
    assert len(d) == len(Xq), 'unexpected Kumo output rows %d' % len(d)
    return as6(d.to_numpy(np.float32), [int(c) for c in d.columns])


def score_kumo(features, path, device):
    with np.load(path, allow_pickle=False) as contexts:
        query = features[:, contexts['cols']]
        splits = []
        for split in range(4):
            folds = []
            for fold in range(14):
                key = f's{split}_f{fold:02d}__'
                held = contexts[key + 'Xq']
                if key + 'rows' in contexts:
                    held = held[:len(contexts[key + 'rows'])]
                combined = np.vstack([held, query])
                args = ('large', device, contexts[key + 'X'], contexts[key + 'y'],
                        combined, 1000 * split + fold)
                try:
                    scores = kumo(*args)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    scores = kumo(*args, ebs=1)
                folds.append(scores[len(held):])
                print(f"Kumo-L split {split + 1}/4, fold {fold + 1}/14", flush=True)
            splits.append(np.mean(folds, 0))
        return np.mean(splits, 0)
