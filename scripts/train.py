"""Train/evaluate an edge-level rigidity classifier on CPU.

Usage:
    python scripts/train.py --data data/generated/edge_small.json --model gin --seeds 0 1 2
    python scripts/train.py --data data/generated/edge_small.json --model features   # shortcut check
    models (expressivity ladder): features < gcn < mpnn ~ gin (1-WL) < dsgin (>1-WL)

Writes results/<run-name>/{config.json, seed<k>/model.pt, seed<k>/metrics.json, summary.json}.
The best-validation-accuracy checkpoint per seed is the one evaluated on test
and the one explainers should load.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import NUM_NODE_FEATURES, record_to_data  # noqa: E402
from src.localize import localize_record, pad_record, resistance_features  # noqa: E402
from src.models import ALL_MODELS, build_model as _build, shortcut_features  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(args):
    model = _build(args.model, NUM_NODE_FEATURES, args.hidden, args.layers, args.dropout, args.readout)
    if args.aux_weight > 0:
        model.enable_aux(args.hidden)
    if getattr(args, "rank_weight", 0) > 0:
        model.enable_rank(args.hidden)
    return model


def logits_for(model, batch, kind):
    if kind == "features":
        return model(batch.feats)
    if getattr(model, "readout", None) == "rgate":
        return model(batch.x, batch.edge_index, batch.batch, batch.candidate, res=batch.res)
    return model(batch.x, batch.edge_index, batch.batch, batch.candidate)


def prepare(rec, args):
    """Record-level transforms (Experiment 6): exact block localization and resistance features."""
    if args.localize:
        rec = localize_record(rec)
        if rec is None:  # u, v share no block: provably independent; handled outside the network
            return None
    if args.readout == "rgate":
        rec = dict(rec, res=resistance_features(rec))
    return rec


class PaddedTrainSet(torch.utils.data.Dataset):
    """Experiment 6 arms B/F: with probability p, replace an example by a 1-sum padded copy (about U[4, pad_max]
    extra vertices, resampled every epoch). Same number of examples per epoch as without augmentation."""

    def __init__(self, recs, args, seed):
        self.recs, self.args, self.rng = recs, args, random.Random(seed + 7919)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        rec = self.recs[i]
        if self.rng.random() < self.args.pad_aug:
            rec = pad_record(rec, self.rng, self.rng.randint(4, self.args.pad_max))
        return record_to_data(prepare(rec, self.args))


def cert_examples(rec, rng):
    """Experiment 8 arm B: certificate-only graph C (vertices of C relabelled) and C - {f} for one random f.
    By minimality of C the candidate is redundant on C and independent on C - {f} (no oracle needed)."""
    C = [tuple(e) for e in rec["cert_edges"]]
    u, v = rec["candidate_edge"]
    verts = sorted({w for e in C for w in e} | {u, v})
    mp = {w: i for i, w in enumerate(verts)}
    Cm = [(mp[a], mp[b]) for a, b in C]
    f = rng.randrange(len(Cm))
    base = {"graph_id": rec["graph_id"] + "~cert", "num_nodes": len(verts), "candidate_edge": [mp[u], mp[v]],
            "circuit_edges": None, "certificates": None}
    full = dict(base, edges=[list(e) for e in Cm], label=1)
    minus = dict(base, edges=[list(e) for i, e in enumerate(Cm) if i != f], label=0)
    return record_to_data(full), record_to_data(minus)


class CertPairSet(torch.utils.data.Dataset):
    """One (C, C - f) pair per redundant training record with a certificate; f resampled every epoch."""

    def __init__(self, recs, seed):
        self.recs = [r for r in recs if r.get("cert_edges")]
        self.rng = random.Random(seed + 104729)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return cert_examples(self.recs[i], self.rng)


class RankPoolSet(torch.utils.data.Dataset):
    """Experiment 8 arm C: oracle-labelled rank-increment examples; `per_epoch` drawn from the pool every epoch."""

    def __init__(self, pool, per_epoch, seed):
        self.pool, self.per_epoch, self.rng = pool, per_epoch, random.Random(seed + 1299709)
        self.resample()

    def resample(self):  # class-balanced draw (amendment, Dec 3, before any training)
        by = {0: [i for i, r in enumerate(self.pool) if r["dr"] == 0], 1: [i for i, r in enumerate(self.pool) if r["dr"] == 1]}
        k = self.per_epoch // 2
        self.idx = [i for c in (0, 1) for i in (self.rng.sample(by[c], k) if len(by[c]) >= k else self.rng.choices(by[c], k=k))]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        r = self.pool[self.idx[i]]
        d = record_to_data(r)
        d.dr = torch.tensor([float(r["dr"])])
        return d


def _collate_pairs(items):
    from torch_geometric.data import Batch
    return Batch.from_data_list([a for a, _ in items]), Batch.from_data_list([b for _, b in items])


def load_splits(args):
    blob = json.loads(Path(args.data).read_text(encoding="utf-8"))
    recs = {"train": [], "val": [], "test": []}
    dropped = 0
    for r in blob["records"]:
        if args.pad_aug > 0 and r["split"] == "train":
            recs["train"].append(r)  # transformed on the fly
            continue
        pr = prepare(r, args)
        if pr is None:
            dropped += 1
            continue
        recs[r["split"]].append(pr)
    if dropped:
        print(f"localization: {dropped} records with no common block dropped (label provably 0)")
    return recs


@torch.no_grad()
def evaluate(model, loader, kind):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    tp = fp = fn = 0
    for batch in loader:
        out = logits_for(model, batch, kind)
        loss_sum += F.cross_entropy(out, batch.y, reduction="sum").item()
        pred = out.argmax(-1)
        correct += (pred == batch.y).sum().item()
        total += batch.y.numel()
        tp += ((pred == 1) & (batch.y == 1)).sum().item()
        fp += ((pred == 1) & (batch.y == 0)).sum().item()
        fn += ((pred == 0) & (batch.y == 1)).sum().item()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"loss": loss_sum / max(total, 1), "acc": correct / max(total, 1), "f1_redundant": f1, "n": total}


def run_seed(args, splits, seed: int, out_dir: Path) -> dict:
    set_seed(seed)
    loaders = {
        s: DataLoader(splits[s], batch_size=args.batch_size, shuffle=(s == "train"))
        for s in ("train", "val", "test")
    }
    if args.pad_aug > 0:
        loaders["train"] = DataLoader(PaddedTrainSet(splits["train_records"], args, seed),
                                      batch_size=args.batch_size, shuffle=True)
    n_batches = len(loaders["train"])
    extra = None
    if getattr(args, "cf_weight", 0) > 0:
        cs = CertPairSet(splits["train_records"], seed)
        extra = ("cert", cs, max(1, len(cs) // n_batches))
    elif getattr(args, "rank_weight", 0) > 0:
        pool = json.loads(Path(args.rank_pool).read_text())["records"]
        n_red = sum(1 for r in splits["train_records"] if r.get("cert_edges"))
        rs = RankPoolSet(pool, 2 * n_red, seed)
        extra = ("rank", rs, max(1, len(rs) // n_batches))
    model = build_model(args)
    if args.init_from:  # Experiment 5 D3 supplementary: start from an existing checkpoint (same architecture)
        init = Path(str(args.init_from).replace("{seed}", str(seed)))
        model.load_state_dict(torch.load(init, weights_only=False)["state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    recurrent = hasattr(model, "rounds")
    round_rng = random.Random(seed)
    if recurrent:
        args.eval_rounds = args.eval_rounds or args.rounds_max

    best_val, best_state, best_epoch, history = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        extra_iter = None
        if extra is not None:
            kind_x, ds_x, bs_x = extra
            if kind_x == "rank":
                ds_x.resample()
            if kind_x == "cert":
                ld = torch.utils.data.DataLoader(ds_x, batch_size=bs_x, shuffle=True, collate_fn=_collate_pairs)
            else:
                ld = DataLoader(ds_x, batch_size=bs_x, shuffle=True)
            extra_iter = iter(ld)
        for batch in loaders["train"]:
            if recurrent:  # a different depth every batch, so depth can change at test time
                model.rounds = round_rng.randint(args.rounds_min, args.rounds_max)
            opt.zero_grad()
            loss = F.cross_entropy(logits_for(model, batch, args.model), batch.y)
            if args.model == "bottleneck":  # Experiment 7: sparse selection, optional certificate supervision
                loss = loss + args.sparsity * model.last_prob.mean()
                if args.cert_weight > 0:
                    has = batch.has_cert[batch.batch[batch.edge_index[0, ::2]]] > 0
                    if has.any():
                        loss = loss + args.cert_weight * F.binary_cross_entropy_with_logits(
                            model.last_scores[has], batch.cert_mask[has])
            if extra_iter is not None:
                xb = next(extra_iter, None)
                if xb is not None and extra[0] == "cert":
                    full, minus = xb
                    sf = logits_for(model, full, args.model)
                    sm = logits_for(model, minus, args.model)
                    sf, sm = sf[:, 1] - sf[:, 0], sm[:, 1] - sm[:, 0]
                    loss = loss + args.cf_weight * (F.softplus(args.cf_margin - sf).mean()
                                                    + F.softplus(args.cf_margin + sm).mean())
                elif xb is not None:
                    loss = loss + args.rank_weight * F.binary_cross_entropy_with_logits(
                        model.rank_logits(xb.x, xb.edge_index, xb.batch, xb.candidate), xb.dr.view(-1))
            if args.aux_weight > 0 and batch.aux_index.numel():
                loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(
                    model.aux_logits(batch.aux_index), batch.aux_y)
            loss.backward()
            opt.step()
        if recurrent:
            model.rounds = args.eval_rounds
        tr = evaluate(model, loaders["train"], args.model)
        va = evaluate(model, loaders["val"], args.model)
        history.append({"epoch": epoch, "train_acc": tr["acc"], "train_loss": tr["loss"],
                        "val_acc": va["acc"], "val_loss": va["loss"]})
        if va["acc"] > best_val:
            best_val, best_epoch = va["acc"], epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % args.log_every == 0 or epoch == 1:
            print(f"  seed {seed} ep {epoch:3d}  train {tr['acc']:.3f} (loss {tr['loss']:.3f})  val {va['acc']:.3f}")

    model.load_state_dict(best_state)
    metrics = {
        "seed": seed,
        "best_epoch": best_epoch,
        "train": evaluate(model, loaders["train"], args.model),
        "val": evaluate(model, loaders["val"], args.model),
        "test": evaluate(model, loaders["test"], args.model),
        "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    seed_dir = out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": vars_jsonable(args)}, seed_dir / "model.pt")
    (seed_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def vars_jsonable(args):
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/generated/edge_small.json")
    p.add_argument("--model", choices=ALL_MODELS, default="gin")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--readout", choices=["sum", "pair", "mean", "rgate"], default="sum",
                   help="sum: candidate pair + whole-graph sum pool; mean: + mean pool (size-normalized); "
                        "pair: candidate pair only")
    p.add_argument("--rounds-min", type=int, default=4, help="recurrent models: fewest rounds per training batch")
    p.add_argument("--rounds-max", type=int, default=10, help="recurrent models: most rounds per training batch")
    p.add_argument("--eval-rounds", type=int, default=None,
                   help="recurrent models: rounds for validation/test and saved default (default: --rounds-max)")
    p.add_argument("--aux-weight", type=float, default=0.0,
                   help="Experiment 3: weight of the auxiliary pairwise loss (records need aux_pairs/aux_labels)")
    p.add_argument("--localize", action="store_true",
                   help="Experiment 6: run the network on the candidate's 2-connected block only")
    p.add_argument("--pad-aug", type=float, default=0.0,
                   help="Experiment 6: probability of replacing a training example by a 1-sum padded copy")
    p.add_argument("--pad-max", type=int, default=40, help="most extra vertices added by --pad-aug")
    p.add_argument("--sparsity", type=float, default=0.05, help="Experiment 7 bottleneck: weight of mean selection prob")
    p.add_argument("--cert-weight", type=float, default=0.0,
                   help="Experiment 7 bottleneck: weight of certificate-membership BCE on redundant examples")
    p.add_argument("--cf-weight", type=float, default=0.0, help="Experiment 8 B: certificate counterfactual loss weight")
    p.add_argument("--cf-margin", type=float, default=1.0, help="Experiment 8 B: margin m")
    p.add_argument("--rank-weight", type=float, default=0.0, help="Experiment 8 C: rank-increment head loss weight")
    p.add_argument("--rank-pool", type=str, default=None, help="Experiment 8 C: oracle-labelled subset pool (json)")
    p.add_argument("--init-from", type=str, default=None,
                   help="initialize from results/.../seed{seed}/model.pt ({seed} is replaced per seed)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--name", type=str, default=None)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    recs = load_splits(args)
    splits = {s: ([] if (s == "train" and args.pad_aug > 0) else [record_to_data(r) for r in v]) for s, v in recs.items()}
    if args.pad_aug > 0:
        splits["train_records"] = recs["train"]
        # unpadded train set for the per-epoch train-accuracy log only
        splits["train"] = [record_to_data(pr) for r in recs["train"] if (pr := prepare(r, args)) is not None]
    if args.model == "features":
        for s in (splits[k] for k in ("train", "val", "test")):
            for d in s:
                d.feats = shortcut_features(d)  # [1, F]; concatenated per batch
    print({s: len(v) for s, v in splits.items() if s != "train_records"})

    name = args.name or f"{args.model}_{args.data.stem}"
    out_dir = ROOT / "results" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars_jsonable(args), indent=2), encoding="utf-8")

    all_metrics = [run_seed(args, splits, s, out_dir) for s in args.seeds]

    def agg(split, key):
        vals = [m[split][key] for m in all_metrics]
        return {"mean": statistics.mean(vals), "std": statistics.pstdev(vals), "values": vals}

    summary = {split: {k: agg(split, k) for k in ("acc", "f1_redundant")} for split in ("train", "val", "test")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n== {name}  ({len(args.seeds)} seeds)")
    for split in ("train", "val", "test"):
        a = summary[split]["acc"]
        print(f"  {split:5s} acc {a['mean']:.3f} ± {a['std']:.3f}")
    print(f"saved to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
