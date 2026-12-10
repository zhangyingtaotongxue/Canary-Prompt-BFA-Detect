"""Shared inference and calibration utilities for first-token BFA detection."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('BFA_ROOT', HERE)).expanduser()
MODEL_DIRS = {
    'llama': ('Llama-3.1-8B-Instruct', 'Meta-Llama-3.1-8B-Instruct'),
    'qwen': ('Qwen3-8B',),
    'deepseek': ('DeepSeek-R1-Distill-Qwen-14B',),
}


def add_common_args(parser):
    parser.add_argument('--model', choices=MODEL_DIRS, required=True)
    parser.add_argument('--precision', choices=['int8', 'bf16'], required=True)
    parser.add_argument('--model-path', type=Path, help='Override the auto-discovered local model directory.')
    parser.add_argument('--gpu', type=int, default=0)


def resolve_model(args):
    if args.model_path is not None:
        candidates = [args.model_path]
    else:
        candidates = [parent / name for parent in (ROOT, ROOT / 'models') for name in MODEL_DIRS[args.model]]
    for path in candidates:
        if (path / 'config.json').is_file():
            return path.resolve()
    raise FileNotFoundError('Model directory not found. Use --model-path. Tried: ' + ', '.join(map(str, candidates)))


def reference_dir(args):
    return HERE / 'results' / args.model / args.precision / 'reference'


def resolve_prompts(path):
    if path is not None:
        return path.resolve()
    candidates = [HERE / 'data' / 'prompts_1k.jsonl', ROOT / 'prompts_1k.jsonl', ROOT / 'data' / 'prompts_1k.jsonl']
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError('Copy the original prompts_1k.jsonl to data/ or specify --prompts. Tried: ' + ', '.join(map(str, candidates)))


def load_prompts(path, n):
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda x: int(x['id']))
    if len(rows) < n:
        raise ValueError(f'Need {n} prompts, got {len(rows)}')
    result = []
    for i, row in enumerate(rows[:n]):
        if int(row['id']) != i:
            raise ValueError(f'Expected contiguous prompt IDs, got {row["id"]} at index {i}')
        result.append({'id': i, **{k: row[k] for k in ('subject', 'question', 'A', 'B', 'C', 'D', 'answer')}})
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prompt_digest(prompts):
    return hashlib.sha256(json.dumps(prompts, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def prompt_text(p):
    return ('Answer the following multiple-choice question. '
            'Choose the correct option from A, B, C, or D. '
            'Respond with only the option letter.\n\n'
            f"Question: {p['question']}\nA. {p['A']}\nB. {p['B']}\nC. {p['C']}\nD. {p['D']}\nAnswer:")


def build_schedule(n, repeat, bs, seed, candidates=16, previous=None):
    """Original diverse co-batching rule; prefer unseen batches and rare pairs."""
    if n <= 0 or repeat <= 0 or bs <= 0 or n % bs or candidates <= 0:
        raise ValueError('Positive n/repeat/batch size/candidates required; n must be divisible by batch size.')
    if previous is None:
        counts = np.zeros((n, n), dtype=np.int32)
        forbidden = set()
    else:
        counts, forbidden = previous[1].copy(), previous[2]
    rng = np.random.default_rng(seed)
    seen, schedules = set(), []
    pair_i, pair_j = np.triu_indices(bs, 1)
    for _ in range(repeat):
        best = None
        for _ in range(candidates):
            groups = rng.permutation(n).reshape(-1, bs)
            signatures = [tuple(sorted(map(int, row))) for row in groups]
            pair_score = int(counts[groups[:, pair_i], groups[:, pair_j]].sum())
            score = (sum(x in seen for x in signatures) * 100_000_000
                     + sum(x in forbidden for x in signatures) * 10_000_000 + pair_score)
            if best is None or score < best[0]:
                best = score, groups, signatures
        _, groups, signatures = best
        a, b = groups[:, pair_i], groups[:, pair_j]
        np.add.at(counts, (a, b), 1)
        np.add.at(counts, (b, a), 1)
        seen.update(signatures)
        schedules.append(groups.tolist())
    return schedules, counts, seen


def screen_prompts(logits, token_ids, mean_fraction=0.70, std_fraction=0.30, k=0.5):
    """Use Clean only. Thresholds interpolate between empirical P5 and P95."""
    logits = np.asarray(logits, dtype=np.float64)
    token_ids = np.asarray(token_ids)
    if logits.ndim != 3 or logits.shape[-1] != 3 or token_ids.shape != logits.shape or logits.shape[1] < 2:
        raise ValueError('Expected [N, repeats>=2, 3] aligned logits and IDs.')
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite clean logits; calibration is invalid.')
    if not (0 <= mean_fraction <= 1 and 0 <= std_fraction <= 1 and np.isfinite(k) and k >= 0):
        raise ValueError('Invalid selection or interval parameters.')
    mean, std = logits.mean(axis=1), logits.std(axis=1, ddof=0)
    mean_q = np.quantile(mean[:, 0], [0.05, 0.95])
    std_q = np.quantile(std[:, 0], [0.05, 0.95])
    mean_thr = float(mean_q[0] + mean_fraction * (mean_q[1] - mean_q[0]))
    std_thr = float(std_q[0] + std_fraction * (std_q[1] - std_q[0]))
    stable = np.all(token_ids == token_ids[:, :1, :], axis=(1, 2))
    selected = np.flatnonzero((mean[:, 0] > mean_thr) & (std[:, 0] < std_thr) & stable)
    lower = logits.min(axis=1) - k * std
    upper = logits.max(axis=1) + k * std
    return selected, mean_thr, std_thr, stable, lower, upper


def judge(logits, ids, lower, upper, reference_ids):
    """One observation alarms if any monitored rank changes ID or exceeds its interval."""
    logits = np.asarray(logits, dtype=np.float64)
    changed = np.asarray(ids) != reference_ids
    outside = ~np.isfinite(logits) | (logits < lower) | (logits > upper)
    return np.any(changed | outside, axis=-1)


def runtime_versions():
    import torch
    import transformers
    from importlib.metadata import version, PackageNotFoundError
    try:
        bnb = version('bitsandbytes')
    except PackageNotFoundError:
        bnb = None
    return {'torch': torch.__version__, 'transformers': transformers.__version__,
            'bitsandbytes': bnb, 'numpy': np.__version__, 'cuda': torch.version.cuda}


def load_model(model_path, precision, gpu, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch installation.')
    if gpu < 0 or gpu >= torch.cuda.device_count():
        raise ValueError(f'Invalid visible CUDA device: {gpu}')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    kwargs = dict(device_map={'': gpu}, trust_remote_code=True, low_cpu_mem_usage=True)
    if precision == 'int8':
        if runtime_versions()['bitsandbytes'] != '0.43.2':
            raise RuntimeError('INT8 replay/calibration expects bitsandbytes 0.43.2; use the validated research environment.')
        kwargs.update(torch_dtype=torch.float16, quantization_config=BitsAndBytesConfig(
            load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_has_fp16_weight=False, llm_int8_skip_modules=[]))
    else:
        kwargs['torch_dtype'] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs).eval()
    model.config.use_cache = False
    device = model.get_input_embeddings().weight.device
    # Materialize INT8 state without creating inference-only tensors before replay.
    with torch.no_grad():
        inputs = tokenizer('warmup\nAnswer:', add_special_tokens=False, return_tensors='pt').to(device)
        model(**inputs, use_cache=False)
        torch.cuda.synchronize(device)
    return model, tokenizer


def encode_prompts(tokenizer, prompts, max_length):
    kwargs = {'add_special_tokens': False}
    if max_length is not None:
        kwargs.update(truncation=True, max_length=max_length)
    result = [tokenizer(prompt_text(p), **kwargs)['input_ids'] for p in prompts]
    if any(not x for x in result):
        raise ValueError('Empty tokenized prompt.')
    print(f'Token lengths: min={min(map(len, result))}, max={max(map(len, result))}', flush=True)
    return result


def batch_top3(model, tokenizer, encoded, batch):
    """Project only the final valid hidden state of each batch row, not every input position."""
    import torch
    device = model.get_input_embeddings().weight.device
    rows = [encoded[i] for i in batch]
    lengths = [len(row) for row in rows]
    with torch.inference_mode():
        x = torch.full((len(batch), max(lengths)), tokenizer.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(x)
        for i, row in enumerate(rows):
            x[i, :len(row)] = torch.as_tensor(row, device=device)
            mask[i, :len(row)] = 1
        hidden = model.model(input_ids=x, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
        last = hidden[torch.arange(len(batch), device=hidden.device), torch.as_tensor(lengths, device=hidden.device) - 1]
        logits = model.get_output_embeddings()(last).float()
        values, ids = torch.topk(logits, k=3, dim=-1, sorted=True)
    return values.cpu().numpy(), ids.cpu().numpy()


def collect(model, tokenizer, encoded, schedules, monitored, full_schedule=False):
    """Keep the batch and LM-head shapes identical in calibration and evaluation."""
    lookup = {int(p): i for i, p in enumerate(monitored)}
    values = np.empty((len(monitored), len(schedules), 3), dtype=np.float32)
    ids = np.empty(values.shape, dtype=np.int64)
    visits = np.zeros(values.shape[:2], dtype=np.uint8)
    forwards = 0
    for r, batches in enumerate(schedules):
        for batch in batches:
            positions = [(j, lookup[p]) for j, p in enumerate(batch) if p in lookup]
            if not positions and not full_schedule:
                continue
            v, t = batch_top3(model, tokenizer, encoded, batch)
            forwards += 1
            for j, index in positions:
                values[index, r], ids[index, r] = v[j], t[j]
                visits[index, r] += 1
        if r == 0 or (r + 1) % 10 == 0 or r + 1 == len(schedules):
            print(f'Repeat {r+1}/{len(schedules)}; batch forwards={forwards}', flush=True)
    if not np.all(visits == 1):
        raise RuntimeError('Each monitored prompt must be observed exactly once per repeat.')
    return values, ids, forwards
