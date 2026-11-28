"""Petit réseau entraîné **de zéro** : CNN de caractères + tête tabulaire (élève de famille 5).

Règle du 28/11 : aucun modèle pré-entraîné. Ici tout est appris sur le train : le vocabulaire de caractères
(les 400 caractères les plus fréquents du train, + PAD et INCONNU), les plongements, les convolutions.

Architecture (≈ 1,6 M paramètres) :
  caractères → plongement 64 → 4 blocs résiduels [conv1d (noyau 5, dilatations 1, 2, 4, 8) → GELU → LayerNorm]
  sur 256 canaux (champ réceptif ≈ 120 caractères, soit une à deux phrases) → moyenne et maximum masqués
  → concaténation avec [14 variables standardisées ‖ indicateur « absentes »] → MLP 2 couches → (V, A).
Pourquoi un CNN de caractères : robuste aux flexions françaises et aux fautes, rapide sur CPU au contrôle du
code (pas d'attention quadratique), et capable de voir l'ordre local des mots (négation, « très bien ! »)
que le TF-IDF ne voit qu'à travers des bigrammes.
Textes longs : fenêtres de 512 caractères coupées aux espaces, sans chevauchement ; chaque fenêtre reçoit la
note de son texte à l'entraînement ; prédiction = moyenne des fenêtres pondérée par leur nombre de caractères
(même règle « moyenne pondérée par la taille » que la cible).
Précision : bf16 si le GPU le permet (RTX 5070), sinon fp16 avec GradScaler (T4 de Colab), float32 sur CPU.
Masquage de 20 % des variables tabulaires par lot (mode texte seul).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .tabular import TabularFeatures

PAD, UNK = 0, 1


def pick_device(device: str = "auto"):
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def char_windows(texts: list[str], size: int = 512) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fenêtres de `size` caractères au plus, coupées à un espace : (fenêtres, indice du texte, poids)."""
    out, idx, w = [], [], []
    for i, t in enumerate(texts):
        t = t or " "
        start = 0
        while start < len(t):
            end = min(len(t), start + size)
            if end < len(t):
                cut = t.rfind(" ", start + size // 2, end)
                end = cut if cut > start else end
            seg = t[start:end]
            out.append(seg); idx.append(i); w.append(max(len(seg), 1))
            start = end
    return out, np.asarray(idx, np.int64), np.asarray(w, np.float64)


@dataclass
class CNNConfig:
    max_chars: int = 512
    vocab_size: int = 400
    emb: int = 64
    channels: int = 256
    blocks: int = 4
    kernel: int = 5
    hidden: int = 256
    dropout: float = 0.1
    epochs: int = 2
    lr: float = 2e-3
    weight_decay: float = 0.01
    batch_chars: int = 131_072          # budget de caractères par lot (lots triés par longueur)
    max_batch: int = 512
    tab_mask_prob: float = 0.2
    seed: int = 0


def build_vocab(texts: list[str], size: int) -> dict[str, int]:
    """Vocabulaire de caractères appris sur le train : les `size` plus fréquents (indices 2…)."""
    c = Counter()
    for t in texts:
        c.update(t)
    return {ch: i + 2 for i, (ch, _) in enumerate(c.most_common(size))}


def encode(texts: list[str], vocab: dict[str, int]) -> list[np.ndarray]:
    return [np.fromiter((vocab.get(ch, UNK) for ch in t), np.int16, len(t)) if t else np.array([UNK], np.int16)
            for t in texts]


def _model(cfg: CNNConfig, n_tab: int):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, c, k, dil, p):
            super().__init__()
            self.conv = nn.Conv1d(c, c, k, padding=dil * (k // 2), dilation=dil)
            self.norm = nn.LayerNorm(c)
            self.drop = nn.Dropout(p)

        def forward(self, x, mask):                       # x : (B, C, L)
            h = nn.functional.gelu(self.conv(x))
            h = self.norm(h.transpose(1, 2)).transpose(1, 2)
            return (x + self.drop(h)) * mask

    class CharCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(cfg.vocab_size + 2, cfg.emb, padding_idx=PAD)
            self.inp = nn.Conv1d(cfg.emb, cfg.channels, 1)
            self.blocks = nn.ModuleList([Block(cfg.channels, cfg.kernel, 2 ** i, cfg.dropout) for i in range(cfg.blocks)])
            d_in = 2 * cfg.channels + (n_tab + 1 if n_tab else 0)
            self.head = nn.Sequential(nn.Linear(d_in, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                      nn.Linear(cfg.hidden, 2))
            self.n_tab = n_tab

        def forward(self, ids, tab=None, tab_missing=None):
            mask = (ids != PAD).unsqueeze(1).to(self.emb.weight.dtype)          # (B, 1, L)
            x = self.inp(self.emb(ids).transpose(1, 2)) * mask
            for b in self.blocks:
                x = b(x, mask)
            n = mask.sum(-1).clamp(min=1)
            mean = x.sum(-1) / n
            mx = x.masked_fill(mask == 0, -1e4).max(-1).values
            h = torch.cat([mean, mx], 1)
            if self.n_tab:
                if tab is None:
                    tab = torch.zeros(len(ids), self.n_tab, device=ids.device, dtype=h.dtype)
                    tab_missing = torch.ones(len(ids), device=ids.device, dtype=h.dtype)
                h = torch.cat([h, tab.to(h.dtype), tab_missing.to(h.dtype).unsqueeze(1)], 1)
            return self.head(h)

    return CharCNN()


def _batches(lengths: np.ndarray, budget: int, max_batch: int, shuffle: bool, rng) -> list[np.ndarray]:
    """Lots triés par longueur (peu de remplissage) sous un budget de caractères ; ordre des lots mélangé."""
    order = np.argsort(lengths, kind="stable")
    out, cur, cur_max = [], [], 0
    for i in order:
        L = int(lengths[i])
        if cur and (max(cur_max, L) * (len(cur) + 1) > budget or len(cur) >= max_batch):
            out.append(np.asarray(cur)); cur, cur_max = [], 0
        cur.append(i); cur_max = max(cur_max, L)
    if cur:
        out.append(np.asarray(cur))
    if shuffle:
        rng.shuffle(out)
    return out


def _collate(seqs, idx, device):
    import torch

    L = max(len(seqs[i]) for i in idx)
    arr = np.zeros((len(idx), L), np.int64)
    for r, i in enumerate(idx):
        arr[r, :len(seqs[i])] = seqs[i]
    return torch.from_numpy(arr).to(device, non_blocking=True)


class CharCNNStudent:
    """Élève CNN de caractères : fit() sur le train, save()/load() (model.pt + meta.json), predict_df()."""

    kind = "charcnn"

    def __init__(self, cfg: CNNConfig | None = None, device: str = "auto"):
        self.cfg = cfg or CNNConfig()
        self.device = pick_device(device)
        self.vocab: dict[str, int] = {}
        self.tab = TabularFeatures()
        self.model = None
        self.meta: dict = {}

    def _amp(self):
        import torch

        if self.device.type != "cuda":
            return None, False
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True          # T4 (Colab) : fp16 + GradScaler

    def fit(self, df: pd.DataFrame, y: pd.DataFrame, tab: TabularFeatures | None = None, teacher: str = "?",
            log=print, on_epoch_end=None) -> dict:
        import torch

        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        t0 = time.time()
        texts = df["clean_text"].fillna("").astype(str).tolist()
        self.vocab = build_vocab(texts, cfg.vocab_size)
        self.tab = tab or TabularFeatures()
        n_tab = len(self.tab.columns)
        wins, tidx, _ = char_windows(texts, cfg.max_chars)
        seqs = encode(wins, self.vocab)
        lengths = np.fromiter((len(s) for s in seqs), np.int64, len(seqs))
        Y = y[["V", "A"]].to_numpy(np.float64)
        y_mu, y_sd = Y.mean(0), Y.std(0)
        Ys = torch.from_numpy(((Y - y_mu) / y_sd).astype(np.float32)[tidx])
        if n_tab:
            X, M, _ = self.tab.transform(df)
            Xt, Mt = torch.from_numpy(X[tidx]), torch.from_numpy(M[tidx])
        self.model = _model(cfg, n_tab).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        dtype, use_scaler = self._amp()
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = sum(len(_batches(lengths, cfg.batch_chars, cfg.max_batch, False, rng)) for _ in range(cfg.epochs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.05)
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        log(f"[charcnn] {len(df):,} textes → {len(seqs):,} fenêtres ; {n_params:,} paramètres ; {steps:,} pas ; "
            f"précision {dtype or 'float32'} sur {self.device}")
        hist = []
        for ep in range(cfg.epochs):
            self.model.train()
            tl, nb, te = 0.0, 0, time.time()
            for b in _batches(lengths, cfg.batch_chars, cfg.max_batch, True, rng):
                ids = _collate(seqs, b, self.device)
                yt = Ys[b].to(self.device)
                tab_b = miss_b = None
                if n_tab:
                    tab_b, miss_b = Xt[b].clone(), Mt[b].clone()
                    hide = torch.rand(len(b)) < cfg.tab_mask_prob
                    tab_b[hide] = 0.0
                    miss_b[hide] = 1.0
                    tab_b, miss_b = tab_b.to(self.device), miss_b.to(self.device)
                with torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None):
                    loss = torch.nn.functional.mse_loss(self.model(ids, tab_b, miss_b).float(), yt)
                opt.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                sched.step()
                tl += float(loss.detach()); nb += 1
                if nb % 2000 == 0:
                    log(f"[charcnn] époque {ep + 1} lot {nb:,} perte {tl / nb:.4f} ({time.time() - te:.0f} s)")
            hist.append({"epoch": ep + 1, "loss": tl / max(nb, 1), "seconds": time.time() - te})
            log(f"[charcnn] époque {ep + 1} : perte {tl / max(nb, 1):.4f} en {time.time() - te:.0f} s")
            if on_epoch_end:
                on_epoch_end(ep, self)
        self.meta = {"kind": self.kind, "teacher": teacher, "config": asdict(cfg), "vocab": self.vocab,
                     "tab": self.tab.as_dict() if n_tab else None, "n_tab": n_tab, "y_mu": y_mu.tolist(),
                     "y_sd": y_sd.tolist(), "n_texts": len(df), "n_params": n_params, "history": hist,
                     "train_seconds": time.time() - t0, "calibration": None}
        return {"n_texts": len(df), "n_windows": len(seqs), "n_params": n_params, "history": hist,
                "seconds_total": time.time() - t0}

    def predict_df(self, df: pd.DataFrame, workers: int = 1, log=print) -> tuple[pd.DataFrame, dict]:
        import torch

        t0 = time.time()
        cfg = self.cfg
        texts = df["clean_text"].fillna("").astype(str).tolist()
        wins, tidx, w = char_windows(texts, cfg.max_chars)
        seqs = encode(wins, self.vocab)
        lengths = np.fromiter((len(s) for s in seqs), np.int64, len(seqs))
        info = {"missing_columns": [], "text_only_rows": 0, "windows": len(seqs)}
        Xt = Mt = None
        if self.meta.get("n_tab"):
            X, M, missing = self.tab.transform(df)
            info.update(missing_columns=missing, text_only_rows=int(M.sum()))
            if missing:
                log(f"[schéma] {len(missing)} variable(s) tabulaire(s) absente(s) ({', '.join(missing[:5])}"
                    f"{'…' if len(missing) > 5 else ''}) : MODE TEXTE SEUL pour toutes les lignes")
            elif info["text_only_rows"]:
                log(f"[schéma] {info['text_only_rows']} ligne(s) avec valeurs manquantes : texte seul pour ces lignes")
            Xt, Mt = torch.from_numpy(X[tidx]), torch.from_numpy(M[tidx])
        dtype, _ = self._amp()
        self.model.eval()
        pred = np.zeros((len(seqs), 2), np.float32)
        with torch.inference_mode():
            for b in _batches(lengths, cfg.batch_chars * 2, cfg.max_batch * 2, False, None):
                ids = _collate(seqs, b, self.device)
                tb = mb = None
                if Xt is not None:
                    tb, mb = Xt[b].to(self.device), Mt[b].to(self.device)
                with torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None):
                    pred[b] = self.model(ids, tb, mb).float().cpu().numpy()
        from .chunking import aggregate

        p = pred * np.asarray(self.meta["y_sd"]) + np.asarray(self.meta["y_mu"])
        s = aggregate(p, tidx, w, len(df))
        out = pd.DataFrame({"id": df["id"].values, "V": s[:, 0], "A": s[:, 1]})
        cal = self.meta.get("calibration")
        if cal:
            for d in ("V", "A"):
                out[d] = cal[d]["m"] + cal[d]["lambda"] * (out[d] - cal[d]["u_ref"])
        info["inference_seconds"] = time.time() - t0
        return out, info

    def save(self, model_dir: Path) -> None:
        import torch

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().float().cpu() for k, v in self.model.state_dict().items()}, model_dir / "model.pt")
        (model_dir / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False))

    @classmethod
    def load(cls, model_dir: Path, device: str = "auto") -> "CharCNNStudent":
        import torch

        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text())
        s = cls(CNNConfig(**meta["config"]), device)
        s.meta, s.vocab = meta, meta["vocab"]
        if meta.get("n_tab"):
            t = meta["tab"]
            s.tab = TabularFeatures(t["columns"], t["mu"], t["sd"])
        s.model = _model(s.cfg, meta.get("n_tab", 0))
        s.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        s.model.to(s.device).eval()
        return s

