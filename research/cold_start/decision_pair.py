"""Matched local New256 readout, frozen before scoring the open Taiwan test."""
import argparse
import csv
import hashlib
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import pandas as pd
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from research.llm import canonical
from research.taiwan.llm import FEATURE_COLUMNS, RAW_COLUMNS, observations
from research.taiwan_decision.local import request


OUT = Path("public/cold-start/decision-pair")
PRIVATE = Path("data/decision_pair")
DESIGN_FILE = Path("public/cold-start/learning/design.csv.gz")
DESIGN_SHA256 = "3747ea244b0794004a3e3d91fbf5b7eacd4c5b3c469d4f6ea528775c66ac1e1d"
CARD_FORMS_SHA256 = "511486d5610210d4f32bafa80e56010bf4b39690be4c5257a2382ad65edbcad7"
MODELS = {
    "tdecision": ("t-tech/T-Decision-1-0.8B", "5dc30f6f882da2d23cbadf9c26169d7f1594e27b"),
    "qwen": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
}
WEIGHTS = {
    "tdecision": ("model-00001-of-00001.safetensors",
                  "fa958d836d2621128ed466b6e18e933e6a04a4c3b7ca6dfa75d9b03f3ac81fa4"),
    "qwen": ("model.safetensors-00001-of-00001.safetensors",
             "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"),
}
N = 256
BATCH = 1
PREFIX = "H2-Taiwan-2026-v1:"
COLUMNS = ["id", "group", "model", "status", "p", "label_mass", "input_tokens", "batch_ms"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_digest(cards):
    data = "".join(card["id"] + "\n" for card in cards).encode()
    return hashlib.sha256(data).hexdigest()


def load_cards():
    if digest(DESIGN_FILE) != DESIGN_SHA256:
        raise ValueError("registered public Taiwan design changed")
    rows = pd.read_csv(DESIGN_FILE, dtype={"id": "string"}).set_index("id")
    test_ids = rows.index[rows.split.eq("test")]
    if len(test_ids) != 1000 or not rows.index.is_unique:
        raise ValueError("expected 1,000 test records and unique IDs")
    ids = sorted(test_ids, key=lambda value: hashlib.sha256((PREFIX + value).encode()).digest())[:N]
    selected = set(ids)
    states = {}
    for obs in observations(DESIGN_FILE):
        key = obs["id"]
        if key in selected:
            facts = obs["fields"]
            raw = {name: facts[name] for name in RAW_COLUMNS}
            raw.update({name: int(rows.at[key, name]) for name in ("AGE", "EDUCATION", "MARRIAGE", "SEX")})
            states[key] = canonical({"raw": raw, "derived": {name: facts[name] for name in FEATURE_COLUMNS}})
    cards = [{"id": key, "group": rows.at[key, "group"], "split": "test", "state": states[key]} for key in ids]
    forms = "".join(canonical(row) + "\n" for row in cards).encode()
    if hashlib.sha256(forms).hexdigest() != CARD_FORMS_SHA256:
        raise ValueError("reconstructed states differ from the originally registered selected forms")
    return cards


def adapter(tokenizer, module, ids):
    """Call the pinned adapter's pure planning hook without connecting a backend."""
    obj = module.TDecisionClient.__new__(module.TDecisionClient)
    obj.tokenizer, obj.token_ids = tokenizer, ids
    obj.model = "offline-new256"
    obj._tokenizer_lock = Lock()
    obj._vllm = obj._llama = False
    return obj


def load_adapters():
    decision_dir = PRIVATE / "tdecision"
    spec = spec_from_file_location("published_tdecision", decision_dir / "src/tdecision_adapter.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    profile = json.loads((decision_dir / "new256-profile.json").read_bytes())
    if (profile["status"] != "verified" or profile["contract_id"] != "oss-new256-ascii-v1"
            or profile["labels"] != list(module.LABELS) or len(set(profile["token_ids"])) != 256):
        raise ValueError("invalid official New256 profile")
    t = AutoTokenizer.from_pretrained(decision_dir, local_files_only=True)
    q = AutoTokenizer.from_pretrained(PRIVATE / "qwen", local_files_only=True)
    q.chat_template = t.chat_template
    if t.pad_token_id is None or t.pad_token_id != q.pad_token_id:
        raise ValueError("tokenizers have incompatible padding IDs")
    return tuple(adapter(tok, module, profile["token_ids"]) for tok in (t, q)), t.pad_token_id


def plan(states, clients):
    planned = []
    for state in states:
        one, two = (client._plan(request(state)) for client in clients)
        if one != two:
            raise ValueError("published tokenizers disagree on the shared prompt or label mapping")
        [[a, b]] = one[0]["token_ids_logprob"]
        if list(one[1][0][2]) != ["false", "true"]:
            raise ValueError("unexpected noul polarity")
        [tokens] = one[0]["input_ids"]
        if len(tokens) >= 4096:
            raise ValueError("prompt exceeds the fixed 4096-token bound")
        planned.append((tokens, a, b))
    return planned


def frozen_design(cards, plans):
    return {
        "schema_version": 1, "cards_count": len(cards), "selected_forms_sha256": CARD_FORMS_SHA256,
        "public_design_sha256": DESIGN_SHA256,
        "selection_id_sha256": id_digest(cards),
        "protocol_sha256": digest(OUT / "protocol.md"), "code_sha256": digest(__file__),
        "evaluation_code_sha256": digest(Path(__file__).with_name("decision_pair_eval.py")),
        "prompt_source_sha256": {
            name: digest(name) for name in ("research/taiwan_decision/local.py",
                                            "research/taiwan_decision/contract.py",
                                            "research/taiwan_fresh/requests.py")},
        "planned_tokens_sha256": hashlib.sha256(json.dumps(plans, separators=(",", ":")).encode()).hexdigest(),
        "batch_size": BATCH, "device": torch.cuda.get_device_name(), "dtype": "bfloat16",
        "attention_backend": "torch_sdpa", "use_hub_kernels": False,
        "versions": {name: version(name) for name in ("torch", "transformers", "accelerate", "tokenizers")},
        "checkpoints": {name: {"repository": repo, "revision": revision,
                               "weight_file": WEIGHTS[name][0], "weight_sha256": WEIGHTS[name][1]}
                        for name, (repo, revision) in MODELS.items()},
    }


def write_frozen(dest, document):
    if dest.exists() and json.loads(dest.read_bytes()) != document:
        raise ValueError(f"{dest.name} differs from the frozen design")
    dest.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def freeze(design):
    release = {**design, "models": {}}
    for name, (repo, revision) in MODELS.items():
        root = PRIVATE / name
        paths = sorted(
            file for file in root.rglob("*") if file.is_file() and ".cache" not in file.parts
            and "__pycache__" not in file.parts)
        files = {file.relative_to(root).as_posix(): digest(file) for file in paths}
        shard, expected_hash = WEIGHTS[name]
        if files.get(shard) != expected_hash:
            raise ValueError(f"{name} weight bytes differ from the pinned LFS SHA-256")
        release["models"][name] = {"repository": repo, "revision": revision, "files_sha256": files}
    write_frozen(OUT / "run_manifest.json", release)


def model_for(name):
    model = AutoModelForImageTextToText.from_pretrained(
        PRIVATE / name, dtype=torch.bfloat16, device_map={"": "cuda"},
        attn_implementation="sdpa", use_kernels=False, local_files_only=True).eval()
    if any(param.dtype != torch.bfloat16 or param.device.type != "cuda" for param in model.parameters()):
        raise ValueError("found model weights outside the common CUDA BF16 runtime")
    return model


@torch.inference_mode()
def logits(model, batch, pad_id):
    lengths = [len(tokens) for tokens, _, _ in batch]
    width = max(lengths)
    input_ids = torch.tensor([tokens + [pad_id] * (width - len(tokens))
                              for tokens, _, _ in batch], device="cuda")
    positions = torch.tensor(lengths, device="cuda") - 1
    attention = (torch.arange(width, device="cuda")[None, :] <= positions[:, None]).long()
    hidden = model.model(input_ids=input_ids, attention_mask=attention, use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(batch), device="cuda"), positions]).float()


def check(model, batch, pad_id):
    for i, (tokens, a, b) in enumerate(batch):
        with torch.inference_mode():
            native = model(input_ids=torch.tensor([tokens], device="cuda"), use_cache=False,
                           logits_to_keep=1).logits[0, 0].float()
        single = logits(model, [batch[i]], pad_id)[0]
        torch.testing.assert_close(single, native, atol=1e-6, rtol=0)
        if not torch.isfinite(single[[a, b]]).all():
            raise ValueError("nonfinite synthetic A/B logits")


def run(name, cards, plans, synthetic, pad_id):
    """Each registered card is attempted once. No partial file is overwritten."""
    path = OUT / f"predictions_{name}.csv"
    if path.exists():
        raise ValueError(f"predictions already exist: {path}")
    model = model_for(name)
    check(model, synthetic, pad_id)
    # Length sorting reduces padding while keeping the selected roster fixed.
    sorted_plans = sorted(zip(cards, plans), key=lambda pair: len(pair[1][0]))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for start in range(0, len(sorted_plans), BATCH):
            items = sorted_plans[start:start + BATCH]
            batch = [item[1] for item in items]
            begin = perf_counter()
            values = None
            status = "ok"
            try:
                full = logits(model, batch, pad_id)
                label_ids = torch.tensor([(a, b) for _, a, b in batch], device="cuda")
                selected = full.gather(1, label_ids).double()
                prob = selected.softmax(dim=1)[:, 1]
                mass = torch.exp(selected.logsumexp(dim=1) - full.logsumexp(dim=1))
                values = torch.stack((prob, mass), dim=1).cpu().tolist()
            except RuntimeError as exc:
                status = type(exc).__name__
            elapsed = round(1000 * (perf_counter() - begin), 3)
            for i, (card, (tokens, _, _)) in enumerate(items):
                p, mass = (None, None) if values is None else values[i]
                row_status = status
                if values is not None and not all(math.isfinite(x) and 0 <= x <= 1 for x in (p, mass)):
                    p, mass, row_status = None, None, "nonfinite_or_out_of_range"
                writer.writerow(dict(id=card["id"], group=card["group"], model=name, status=row_status,
                                     p=p, label_mass=mass, input_tokens=len(tokens), batch_ms=elapsed))
            stream.flush()
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["register", "smoke", "score"])
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("The dedicated environment needs a BF16 CUDA GPU.")
    clients, pad_id = load_adapters()
    synthetic = plan(['{"PAY_0":0}', '{"LIMIT_BAL":100000,"BILL_AMT1":87000,"PAY_0":6}'], clients)
    if args.stage == "smoke":
        for name in MODELS:
            model = model_for(name)
            check(model, synthetic, pad_id)
            print(name, "synthetic matched", flush=True)
            del model
            torch.cuda.empty_cache()
        return
    cards = load_cards()
    plans = plan([card["state"] for card in cards], clients)
    design = frozen_design(cards, plans)
    write_frozen(OUT / "design_freeze.json", design)
    if args.stage == "register":
        return
    freeze(design)
    for name in MODELS:
        run(name, cards, plans, synthetic, pad_id)
        print(name, "scored", flush=True)
    frozen = {name: digest(OUT / f"predictions_{name}.csv") for name in MODELS}
    (OUT / "prediction_freeze.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
