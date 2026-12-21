"""Fine-tune the lip-reading model on your own calibration clips, entirely on this Mac.

Steps:
 1. Mouth-crop every clip in calibration_data/ with the same face/mouth processing the app uses.
 2. Hold out every 6th clip as a test set the model never trains on.
 3. Measure word error rate (WER) on the test set with the current model, exactly as the app decodes.
 4. Fine-tune on the remaining clips (Apple GPU), keeping the epoch with the best validation loss.
 5. Measure WER again. Only if it improved, save the personal model to
    benchmarks/LRS3/models/personal/ and write configs/personal.ini for the app.

Nothing leaves the machine. Usage:  python personalize.py [--epochs 20] [--lr 2e-5]
"""
import argparse
import copy
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E  # noqa: E402
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask, pad_list  # noqa: E402
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos  # noqa: E402
from espnet.nets.pytorch_backend.transformer.mask import target_mask  # noqa: E402
from pipelines.pipeline import InferencePipeline  # noqa: E402

BASE_CONFIG = "configs/LRS3_V_WER19.1.ini"
BASE_DIR = "benchmarks/LRS3/models/LRS3_V_WER19.1"
OUT_DIR = "benchmarks/LRS3/models/personal"
OUT_CONFIG = "configs/personal.ini"
DATA_DIR = "calibration_data"
CACHE_DIR = os.path.join(DATA_DIR, "crops")
MEAN, STD = 0.421, 0.165  # normalisation the model was trained with


# ---------- data ----------

def load_labels():
    with open(os.path.join(DATA_DIR, "labels.tsv")) as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def mouth_crops(pipeline, rows):
    """96x96 grayscale mouth crops per clip (cached), using the app's own detector + cropper."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    items = []
    for n, (name, text) in enumerate(rows, 1):
        cache = os.path.join(CACHE_DIR, name.replace(".mp4", ".npy"))
        if not os.path.exists(cache):
            path = os.path.join(DATA_DIR, name)
            try:
                landmarks = pipeline.process_landmarks(path, None)
                video = pipeline.dataloader.load_video(path)
                crops = pipeline.dataloader.video_process(video, landmarks)
                np.save(cache, np.asarray(crops, dtype=np.uint8))
            except Exception as e:
                print(f"  skipping {name}: {e}", flush=True)
                continue
        items.append({"name": name, "text": text, "crops": np.load(cache)})
        if n % 20 == 0:
            print(f"  prepared {n}/{len(rows)} clips", flush=True)
    return items


def tokenize_fn():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file="pipelines/tokens/unigram5000.model")
    units = [l.split()[0] for l in open("pipelines/tokens/unigram5000_units.txt").read().splitlines()]
    ids = {u: i + 1 for i, u in enumerate(units)}  # 0 is <blank>
    unk = ids["<unk>"]
    return lambda text: torch.tensor([ids.get(p, unk) for p in sp.encode(text, out_type=str)], dtype=torch.long)


def train_view(crops):
    """Light augmentation for small-data fine-tuning: small crop shift, flip, brief time masks."""
    x = torch.from_numpy(crops).float() / 255.0  # (T, 96, 96)
    i, j = random.randint(2, 6), random.randint(2, 6)  # within 2px of the centre crop
    x = x[:, i:i + 88, j:j + 88]
    if random.random() < 0.5:
        x = torch.flip(x, dims=[2])
    T = x.shape[0]
    for start in range(0, T, 25):  # occasionally hide up to 0.16 s
        if random.random() < 0.2:
            w = random.randint(1, 4)
            s = random.randint(start, max(start, min(T - w, start + 25 - w)))
            x[s:s + w] = x.mean(0)
    return ((x - MEAN) / STD).unsqueeze(0)  # (1, T, 88, 88)


def eval_view(crops):
    x = torch.from_numpy(crops).float() / 255.0
    x = torchvision.transforms.functional.center_crop(x, [88, 88])
    return ((x - MEAN) / STD).unsqueeze(0)


# ---------- model ----------

def build_trainable(device):
    args = argparse.Namespace(**json.load(open(os.path.join(BASE_DIR, "model.json")))[2])
    args.ctc_type = "builtin"  # GPU-free CTC implementation; same weights
    model = E2E(5049, args)
    model.load_state_dict(torch.load(os.path.join(BASE_DIR, "model.pth"), map_location="cpu"))
    return model.to(device), args.mtlalpha


def batch_loss(model, mtlalpha, views, targets, device):
    lens = torch.tensor([v.shape[1] for v in views])
    T = int(lens.max())
    x = torch.zeros(len(views), 1, T, 88, 88)
    for b, v in enumerate(views):
        x[b, :, : v.shape[1]] = v
    x = x.to(device)
    hs, hmask = model.encoder(x, make_non_pad_mask(lens).unsqueeze(1).to(device))
    # CTC on CPU (not implemented on Apple GPU)
    lp = model.ctc.ctc_lo(model.ctc.dropout(hs)).log_softmax(-1).transpose(0, 1).cpu()
    ctc = torch.nn.functional.ctc_loss(
        lp, torch.cat(targets), lens, torch.tensor([len(t) for t in targets]),
        zero_infinity=True, reduction="sum") / len(views)
    ys_in, ys_out = add_sos_eos(pad_list(targets, -1), model.sos, model.eos, -1)
    ys_in, ys_out = ys_in.to(device), ys_out.to(device)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, -1), hs, hmask)
    att = model.criterion(pred, ys_out)
    return mtlalpha * ctc.to(device) + (1 - mtlalpha) * att


# ---------- evaluation ----------

def word_errors(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def evaluate(pipeline, items, label):
    """Decode exactly like the app (beam search + language model) and report WER."""
    errs = words = 0
    results = []
    t0 = time.time()
    for it in items:
        hyp = pipeline.model.infer(eval_view(it["crops"])).strip()
        e, n = word_errors(it["text"], hyp)
        errs, words = errs + e, words + n
        results.append((it["text"], hyp, e, n))
    wer = errs / max(words, 1)
    print(f"\n{label}: word error rate {wer:.1%} on {len(items)} held-out clips "
          f"({errs}/{words} words wrong, {time.time() - t0:.0f}s)", flush=True)
    return wer, results


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=2, help="clips per weight update")
    ap.add_argument("--train-layers", type=int, default=3,
                    help="how many of the 12 encoder layers to adapt (from the bottom)")
    ap.add_argument("--train-decoder", action="store_true",
                    help="also fine-tune the text decoder (needs more memory)")
    ap.add_argument("--patience", type=int, default=3)
    opts = ap.parse_args()
    random.seed(0)
    torch.manual_seed(0)

    rows = load_labels()
    if len(rows) < 30:
        sys.exit(f"Only {len(rows)} calibration clips found; record at least 30 (ideally 100+) with calibrate.py.")

    print(f"Loading the app's lip-reading pipeline...", flush=True)
    pipeline = InferencePipeline(BASE_CONFIG, device=torch.device("cpu"), detector="mediapipe", face_track=True)

    print(f"Finding your mouth in {len(rows)} clips...", flush=True)
    items = mouth_crops(pipeline, rows)
    tok = tokenize_fn()
    for it in items:
        it["ids"] = tok(it["text"])

    test = items[5::6]
    rest = [it for k, it in enumerate(items) if k % 6 != 5]
    val = rest[6::7]
    train = [it for k, it in enumerate(rest) if k % 7 != 6]
    print(f"Clips: {len(train)} train, {len(val)} validation, {len(test)} test (never trained on)", flush=True)

    before_file = os.path.join(DATA_DIR, "before.json")
    test_names = [it["name"] for it in test]
    cached = json.load(open(before_file)) if os.path.exists(before_file) else None
    if cached and cached["names"] == test_names:
        before_wer, before = cached["wer"], [tuple(r) for r in cached["results"]]
        print(f"\nBEFORE (original model): word error rate {before_wer:.1%} (measured earlier)", flush=True)
    else:
        before_wer, before = evaluate(pipeline, test, "BEFORE (original model)")
        json.dump({"names": test_names, "wer": before_wer, "results": before}, open(before_file, "w"))

    # free the evaluation copy while training (16 GB Macs share memory with the GPU)
    import gc
    del pipeline
    gc.collect()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, mtlalpha = build_trainable(device)
    # Adapt the visual front end (how your lips look and move) and the first few encoder layers.
    # Everything that models English (upper encoder layers, decoder) stays fixed: this is what
    # differs between you and the original training speakers, and it fits in 16 GB of memory.
    for p in model.parameters():
        p.requires_grad = False
    adapt = [model.encoder.frontend, model.encoder.embed] + \
        [model.encoder.encoders[i] for i in range(opts.train_layers)]
    if opts.train_decoder:
        adapt.append(model.decoder)
    for module in adapt:
        for p in module.parameters():
            p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Fine-tuning {sum(p.numel() for p in trainable) / 1e6:.0f}M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters", flush=True)
    opt = torch.optim.AdamW(trainable, lr=opts.lr, weight_decay=0.01)

    def val_loss():
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for k in range(0, len(val), opts.batch):
                chunk = val[k:k + opts.batch]
                tot += batch_loss(model, mtlalpha, [eval_view(i["crops"]) for i in chunk],
                                  [i["ids"] for i in chunk], device).item() * len(chunk)
        return tot / len(val)

    best = val_loss()
    best_state, bad = None, 0
    print(f"\nTraining on {device}. Validation loss before training: {best:.3f}", flush=True)
    for epoch in range(1, opts.epochs + 1):
        model.train()
        # keep BatchNorm running statistics fixed: with one clip per step they would drift
        # away from what the rest of the network expects (classic small-batch fine-tuning issue)
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.eval()
        random.shuffle(train)
        t0, tot = time.time(), 0.0
        opt.zero_grad()
        steps = list(range(0, len(train), opts.batch))
        for n, k in enumerate(steps, 1):
            chunk = train[k:k + opts.batch]
            loss = batch_loss(model, mtlalpha, [train_view(i["crops"]) for i in chunk],
                              [i["ids"] for i in chunk], device)
            (loss / opts.accum).backward()
            tot += loss.item() * len(chunk)
            if n % opts.accum == 0 or n == len(steps):
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                opt.step()
                opt.zero_grad()
            if n % 20 == 0:
                print(f"   epoch {epoch}: {n}/{len(steps)} clips ({time.time() - t0:.0f}s)", flush=True)
        v = val_loss()
        mark = ""
        if v < best:
            best, bad, mark = v, 0, "  <- best so far"
            best_state = {k: t.detach().to("cpu").clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        print(f"epoch {epoch:2d}: train loss {tot / len(train):.3f}, validation loss {v:.3f} "
              f"({time.time() - t0:.0f}s){mark}", flush=True)
        if bad >= opts.patience:
            print("Validation loss stopped improving; stopping early.", flush=True)
            break

    if best_state is None:
        print("\nTraining never beat the original model on validation clips. Keeping the original.", flush=True)
        return

    del model, opt
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    print("\nReloading the app pipeline to measure the personalised model...", flush=True)
    pipeline = InferencePipeline(BASE_CONFIG, device=torch.device("cpu"), detector="mediapipe", face_track=True)
    pipeline.model.model.load_state_dict(best_state)
    after_wer, after = evaluate(pipeline, test, "AFTER (personalised model)")

    print("\nExamples (said -> before -> after):", flush=True)
    for (ref, b, _, _), (_, a, _, _) in list(zip(before, after))[:10]:
        print(f"  {ref}\n     before: {b}\n     after:  {a}", flush=True)

    if after_wer < before_wer:
        os.makedirs(OUT_DIR, exist_ok=True)
        torch.save(best_state, os.path.join(OUT_DIR, "model.pth"))
        shutil.copy(os.path.join(BASE_DIR, "model.json"), os.path.join(OUT_DIR, "model.json"))
        with open(BASE_CONFIG) as f:
            cfg = f.read().replace(BASE_DIR, OUT_DIR)
        with open(OUT_CONFIG, "w") as f:
            f.write(cfg)
        print(f"\nIMPROVED: {before_wer:.1%} -> {after_wer:.1%} word error rate. "
              f"Saved personal model; run the app with config_filename=./{OUT_CONFIG}", flush=True)
    else:
        print(f"\nNo improvement ({before_wer:.1%} -> {after_wer:.1%}). Personal model NOT saved; "
              f"the app keeps the original.", flush=True)


if __name__ == "__main__":
    main()
