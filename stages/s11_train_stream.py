"""Etapa 11 — entrenamiento en streaming con early stopping (fases A, B y C en una sola instancia).

Dos hilos:
  productor: elige sujetos de TRAIN al azar (VitalDB y MIMIC alternos), descarga UN registro cada vez
             (varios en paralelo), lo preprocesa en memoria, extrae ventanas y descarta la señal.
  consumidor (GPU): toma ventanas de la cola, entrena con lotes de `shard_windows`, evalúa cada
             `eval_every_shards` lotes en la validación FIJA de s10 y aplica early stopping.
Fase A: LoRA autosupervisada (parches enmascarados + siguiente bloque) con ventanas aleatorias de 60 s.
Fase BC: cabezas 'stable' y 'pre' a la vez (cada una con su early stopping), backbone congelado.
Cuando acaba BC (o se alcanza un tope de tiempo/registros) se para el productor y se calibra.
Checkpoint y progreso a Drive cada `ckpt_every_min`: si la instancia cae, se reanuda.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import json
import queue
import threading
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common.model import ProbHead, abp_batch, last_position, load_wrapper, quantize_target, split_context_target
from common.prep import process, random_windows, training_windows, windows_ending
from common.sources import fetch, subjects_in
from common.store import local, pull, push, run_stage

STAGE = "s11_train_stream"
EVAL = "s10_eval_sets"


# ---------------------------------------------------------------- pérdidas fase A
def next_pred_loss(out: dict) -> torch.Tensor:
    pred, patches, mask = out["next_pred"], out["patches"], out["patch_mask"]
    losses = []
    for k in range(1, pred.shape[2] + 1):
        valid = mask[:, k:] & mask[:, :-k]
        if valid.any():
            losses.append(F.mse_loss(pred[:, :-k, k - 1][valid], patches[:, k:][valid]))
    return torch.stack(losses).mean()


def masked_loss(model, batch, ratio: float = 0.3) -> torch.Tensor:
    with torch.no_grad():
        pm = model(batch, task="masked")["patch_mask"]
    m = pm & (torch.rand_like(pm.float()) < ratio)
    out = model(batch, task="masked", extra_content_mask=m)
    return F.mse_loss(out["reconstructed"][m], out["patches"][m])


def loss_A(model, x, P):
    b = abp_batch(x, P)
    return masked_loss(model, b) + next_pred_loss(model(b, task="next_pred"))


def step_A(model, x, P, scale: float) -> float:
    """Una micro-iteración de la fase A con retropropagación SEPARADA de cada pérdida:
    nunca hay dos grafos de activaciones de CARMEN en memoria a la vez."""
    b = abp_batch(x, P)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l1 = masked_loss(model, b)
    (l1 * scale).backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        l2 = next_pred_loss(model(b, task="next_pred"))
    (l2 * scale).backward()
    return float(l1) + float(l2)


# ---------------------------------------------------------------- cabezas
def encode(w, x: torch.Tensor, cfg: dict):
    s = cfg["signal"]
    ctx, tgt, mu, sd = split_context_target(x, s["score_context_s"], s["block_s"], s["head_fs"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        b = abp_batch(ctx, w.patch_size)
        h = last_position(w.model(b, task="next_pred"), b).float()
    return h, torch.stack([mu, sd], -1) / 100.0, tgt, mu, sd


def head_loss(w, head, x, cfg, reduction="mean"):
    hc = cfg["train"]["head"]
    h, st, tgt, mu, sd = encode(w, x, cfg)
    y = quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"])
    return F.cross_entropy(head(h, st).flatten(0, 1), y.flatten(), reduction=reduction)


def load_backbone(cfg: dict, lora_file=None):
    """CARMEN + LoRA (fase A) congelados; lo reutilizan s05 y s08."""
    w = load_wrapper(cfg)
    lc = cfg["lora"]
    w.inject_lora(rank=lc["r"], alpha=lc["alpha"], dropout_p=0.0, target_modules=tuple(lc["target_modules"]))
    f = lora_file or local(STAGE, "lora_best.pt")
    if f.exists():
        w.model.load_state_dict(torch.load(f, map_location="cuda"), strict=False)
    w.model.eval()
    for p in w.model.parameters():
        p.requires_grad_(False)
    return w


# ---------------------------------------------------------------- productor
class Producer(threading.Thread):
    def __init__(self, cfg: dict):
        super().__init__(daemon=True)
        self.cfg, self.q = cfg, queue.Queue(maxsize=cfg["stream"]["prefetch_records"])
        self.stop = threading.Event()
        self.stats = collections.Counter()
        rng = np.random.default_rng(cfg["seed"] + 11)
        self.pools = {db: subjects_in(db, "train", cfg) for db in cfg["eval_sets"]}
        for p in self.pools.values():
            rng.shuffle(p)
        self.inflight = collections.Counter()
        self.lock = threading.Lock()

    def _one(self, db: str, subj: str) -> None:
        if self.stop.is_set():
            return
        seed = int(hashlib.sha256(subj.encode()).hexdigest()[:8], 16)
        t0 = time.time()
        try:
            r = fetch(db, subj, self.cfg, np.random.default_rng(seed))
            self.stats["download_s"] += time.time() - t0
            if r is None:
                self.stats["no_abp"] += 1
                return
            x, idx, _ = process(r["abp"], r["fs"], self.cfg, r["vaso"])
            wins = training_windows(x, idx, self.cfg, np.random.default_rng(seed))
            self.stats[f"records_{db}"] += 1
            self.stats["hours"] += len(x) / 100 / 3600
            while not self.stop.is_set():
                try:
                    self.q.put(wins, timeout=5)
                    break
                except queue.Full:
                    continue
        except Exception as e:  # noqa: BLE001
            self.stats["errors"] += 1
            print(f"[productor] {db}/{subj}: {e!r}")
        finally:
            with self.lock:
                self.inflight[db] -= 1

    def _next_db(self) -> str:
        """Equilibrio 50/50 de registros ÚTILES por base: se pide a la base con menos registros
        útiles + en curso (los sujetos sin ABP de MIMIC se compensan pidiendo más de MIMIC)."""
        with self.lock:
            return min(self.pools, key=lambda d: self.stats[f"records_{d}"] + self.inflight[d])

    def run(self) -> None:
        iters = {db: iter(p * 100) for db, p in self.pools.items()}
        with cf.ThreadPoolExecutor(self.cfg["stream"]["download_workers"]) as ex:
            futs = collections.deque()
            while not self.stop.is_set():
                db = self._next_db()
                subj = next(iters[db], None)
                if subj is None:
                    break
                with self.lock:
                    self.inflight[db] += 1
                futs.append(ex.submit(self._one, db, subj))
                while len(futs) >= self.cfg["stream"]["download_workers"] * 2:
                    futs.popleft().result()
            for f in futs:
                f.cancel()


def take(prod: Producer, keys: tuple[str, ...], n: int, buf: dict) -> dict[str, np.ndarray]:
    """Reúne al menos n ventanas de la primera clave pedida (las demás claves se acumulan aparte)."""
    t0 = time.time()
    while sum(len(a) for a in buf[keys[0]]) < n:
        try:
            wins = prod.q.get(timeout=30)
        except queue.Empty:
            if not prod.is_alive():                  # sujetos agotados: entrena con lo que haya
                break
            continue
        for k in keys:
            if len(wins[k]):
                buf[k].append(wins[k])
    prod.stats["wait_gpu_s"] += time.time() - t0
    out = {}
    for k in keys:
        out[k] = np.concatenate(buf[k]) if buf[k] else np.zeros((0, 1), np.float32)
        buf[k] = []
    return out


# ---------------------------------------------------------------- validación fija (de s10)
def val_windows(cfg: dict, root, idx: pd.DataFrame) -> dict[str, torch.Tensor]:
    s, T, cap = cfg["signal"], cfg["events"]["primary_threshold"], cfg["stream"]["val_windows"]
    L = s["score_context_s"] + s["block_s"]
    rng = np.random.default_rng(cfg["seed"] + 7)
    out = {"random": [], "stable": [], "pre": []}
    v = idx[(idx.split == "val") & (idx["T"] == T)]
    for (db, rec), g in v.groupby(["db", "rec"]):
        x = np.load(root / db / f"{rec}.npy").astype(np.float32)
        out["random"].append(random_windows(x, 8, 60, rng))
        out["stable"].append(windows_ending(x, g[g.win_type == "stable"].t_s.to_numpy()[::10], L))
        out["pre"].append(windows_ending(x, g[g.win_type == "pre_event"].t_s.to_numpy(), L))
    res = {}
    for k, a in out.items():
        a = np.concatenate([z for z in a if len(z)]) if any(len(z) for z in a) else np.zeros((0, 1), np.float32)
        if len(a) > cap:
            a = a[rng.choice(len(a), cap, replace=False)]
        res[k] = torch.from_numpy(a)
    print("validación fija:", {k: tuple(v.shape) for k, v in res.items()})
    return res


@torch.no_grad()
def eval_A(model, xv, P, bs):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = [float(loss_A(model, xv[i:i + bs].cuda(), P)) for i in range(0, len(xv), bs)]
    model.train()
    return float(np.mean(v))


@torch.no_grad()
def eval_head(w, head, xv, cfg, bs):
    tot, n = 0.0, 0
    for i in range(0, len(xv), bs):
        x = xv[i:i + bs].cuda()
        tot += float(head_loss(w, head, x, cfg, reduction="sum"))
        n += len(x) * head.n_out
    return tot / max(n, 1)


# ---------------------------------------------------------------- calibración
@torch.no_grad()
def calibrate(w, head, xv, cfg, bs) -> dict:
    hc = cfg["train"]["head"]
    L, Y = [], []
    for i in range(0, len(xv), bs):
        h, st, tgt, mu, sd = encode(w, xv[i:i + bs].cuda(), cfg)
        L.append((head(h, st) * head.log_temp.exp()).float().cpu())
        Y.append(quantize_target(tgt, mu, sd, hc["n_bins"], hc["clip_sd"]).cpu())
    L, Y = torch.cat(L).flatten(0, 1), torch.cat(Y).flatten()
    temps = torch.linspace(0.5, 3.0, 26)
    nll = [float(F.cross_entropy(L / t, Y)) for t in temps]
    T = float(temps[int(np.argmin(nll))])
    head.log_temp.data = torch.tensor(np.log(T), device=head.log_temp.device)
    P = F.softmax(L / T, -1)
    pit = (P.cumsum(-1).gather(-1, Y[:, None]).squeeze() - 0.5 * P.gather(-1, Y[:, None]).squeeze()).numpy()
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    return {"temperature": T, "nll_val": min(nll), "pit_hist": hist.tolist(),
            "pit_max_dev": float(np.abs(hist / max(hist.sum(), 1) - 0.1).max())}


# ---------------------------------------------------------------- principal
def main(cfg: dict) -> None:
    st, tr = cfg["stream"], cfg["train"]
    ev = pull(cfg, EVAL)
    pull(cfg, STAGE)                                         # checkpoint previo, si lo hay
    idx = pd.read_parquet(ev / "index.parquet")
    val = val_windows(cfg, ev / "signals", idx)

    w = load_wrapper(cfg)
    lc = cfg["lora"]
    w.inject_lora(rank=lc["r"], alpha=lc["alpha"], dropout_p=lc["dropout"], target_modules=tuple(lc["target_modules"]))
    model, P = w.model, w.patch_size
    nb = cfg["signal"]["block_s"] * cfg["signal"]["head_fs"]
    heads = {k: ProbHead(w.d_model, n_out=nb, n_bins=tr["head"]["n_bins"]).cuda() for k in ("stable", "pre")}

    ck = local(STAGE, "checkpoint.pt")
    state = {"phase": "A", "shard": 0, "best": {"A": 1e9, "stable": 1e9, "pre": 1e9},
             "bad": {"A": 0, "stable": 0, "pre": 0}, "done": {"A": False, "stable": False, "pre": False}, "log": []}
    if ck.exists():
        c = torch.load(ck, map_location="cuda")
        model.load_state_dict(c["lora"], strict=False)
        for k in heads:
            heads[k].load_state_dict(c["heads"][k])
        state = c["state"]
        print("reanudo desde", state["phase"], "lote", state["shard"])
        if state["phase"] == "BC":                   # fase A ya cerrada: LoRA óptima y congelada
            model.load_state_dict(torch.load(local(STAGE, "lora_best.pt")), strict=False)
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()

    opt_A = torch.optim.AdamW(w.lora_parameters(), lr=tr["pretrain"]["lr"], weight_decay=0.01)
    opt_h = {k: torch.optim.AdamW([p for p in h.parameters() if p.requires_grad], lr=tr["head"]["lr"]) for k, h in heads.items()}

    prod = Producer(cfg)
    prod.start()
    buf = collections.defaultdict(list)
    t_start, t_ck = time.time(), time.time()

    def save(final=False):
        torch.save({"lora": {k: v for k, v in model.state_dict().items() if "lora" in k},
                    "heads": {k: h.state_dict() for k, h in heads.items()}, "state": state}, ck)
        local(STAGE, "progress.json").write_text(json.dumps(
            {"state": {k: v for k, v in state.items() if k != "log"}, "last": state["log"][-5:],
             "producer": dict(prod.stats), "elapsed_h": round((time.time() - t_start) / 3600, 2), "final": final},
            indent=2, default=float))
        pd.DataFrame(state["log"]).to_csv(local(STAGE, "log.csv"), index=False)
        push(cfg, STAGE)

    try:
        while not all(state["done"].values()):
            if (time.time() - t_start) / 3600 > st["max_hours"]:
                print("tope de tiempo alcanzado"); break
            # ---------------- fase A: LoRA autosupervisada
            if state["phase"] == "A":
                x = torch.from_numpy(take(prod, ("random",), st["shard_windows"], buf)["random"])
                model.train()
                perm = torch.randperm(len(x))
                losses = []
                mb, acc = tr["pretrain"]["batch_size"], tr["pretrain"]["accum_steps"]
                opt_A.zero_grad()
                for j, i in enumerate(range(0, len(x), mb), start=1):
                    losses.append(step_A(model, x[perm[i:i + mb]].cuda(), P, 1.0 / acc))
                    if j % acc == 0:                         # lote efectivo = batch_size x accum_steps
                        torch.nn.utils.clip_grad_norm_(w.lora_parameters(), 1.0)
                        opt_A.step(); opt_A.zero_grad()
                state["shard"] += 1
                rec = {"phase": "A", "shard": state["shard"], "train": float(np.mean(losses))}
                if state["shard"] % st["eval_every_shards"] == 0:
                    vl = eval_A(model, val["random"], P, tr["pretrain"]["batch_size"])
                    rec["val"] = vl
                    if vl < state["best"]["A"] - 1e-4:
                        state["best"]["A"], state["bad"]["A"] = vl, 0
                        torch.save({k: v for k, v in model.state_dict().items() if "lora" in k}, local(STAGE, "lora_best.pt"))
                    else:
                        state["bad"]["A"] += 1
                    if state["bad"]["A"] >= tr["pretrain"]["patience_evals"]:
                        state["done"]["A"], state["phase"] = True, "BC"
                        model.load_state_dict(torch.load(local(STAGE, "lora_best.pt")), strict=False)
                        for p in model.parameters():
                            p.requires_grad_(False)
                        model.eval()
                        print("fase A terminada por early stopping")
            # ---------------- fase BC: cabezas
            else:
                wins = take(prod, ("stable", "pre"), st["shard_windows"], buf)
                rec = {"phase": "BC", "shard": state["shard"] + 1}
                for k, key in (("stable", "stable"), ("pre", "pre")):
                    if state["done"][k] or len(wins[key]) == 0:
                        continue
                    x = torch.from_numpy(wins[key])
                    perm = torch.randperm(len(x)); losses = []
                    for i in range(0, len(x), tr["head"]["batch_size"]):
                        loss = head_loss(w, heads[k], x[perm[i:i + tr["head"]["batch_size"]]].cuda(), cfg)
                        opt_h[k].zero_grad(); loss.backward(); opt_h[k].step()
                        losses.append(float(loss))
                    rec[f"train_{k}"] = float(np.mean(losses))
                state["shard"] += 1
                if state["shard"] % st["eval_every_shards"] == 0:
                    for k in ("stable", "pre"):
                        if state["done"][k] or len(val[k]) == 0:
                            continue
                        vl = eval_head(w, heads[k], val[k], cfg, tr["head"]["batch_size"])
                        rec[f"val_{k}"] = vl
                        if vl < state["best"][k] - 1e-4:
                            state["best"][k], state["bad"][k] = vl, 0
                            torch.save(heads[k].state_dict(), local(STAGE, f"head_{k}.pt"))
                        else:
                            state["bad"][k] += 1
                        if state["bad"][k] >= tr["head"]["patience_evals"]:
                            state["done"][k] = True
                            print(f"cabeza {k} terminada por early stopping")
            rec |= {"records": prod.stats["records_vitaldb"] + prod.stats["records_mimic3wdb"],
                    "wait_gpu_s": round(prod.stats["wait_gpu_s"]), "min": round((time.time() - t_start) / 60, 1)}
            state["log"].append(rec)
            print(json.dumps(rec, default=float))
            if time.time() - t_ck > tr["pretrain"]["ckpt_every_min"] * 60:
                save(); t_ck = time.time()
    finally:
        prod.stop.set()                                          # early stopping corta también la descarga

    # ---------------- calibración y salida
    report = {}
    for k in ("stable", "pre"):
        f = local(STAGE, f"head_{k}.pt")
        if f.exists():
            heads[k].load_state_dict(torch.load(f))
        if len(val[k]):
            report[k] = calibrate(w, heads[k], val[k], cfg, tr["head"]["batch_size"])
        torch.save(heads[k].state_dict(), f)
    report["producer"] = dict(prod.stats)
    json.dump(report, open(local(STAGE, "calibration.json"), "w"), indent=2, default=float)
    print(json.dumps(report, indent=2, default=float))
    save(final=True)


if __name__ == "__main__":
    run_stage(STAGE, main)
