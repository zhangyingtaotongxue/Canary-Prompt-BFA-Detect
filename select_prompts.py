#!/usr/bin/env python3
"""Step 1: collect clean Top-3 observations, select probes and calibrate intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import (add_common_args, resolve_model, resolve_prompts, reference_dir, load_prompts,
                    write_json, prompt_digest, build_schedule, screen_prompts,
                    load_model, encode_prompts, collect, runtime_versions)


def load_selected_ids(path, model, precision, n):
    try:
        selected = json.loads(path.read_text(encoding='utf-8'))[model][precision]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'{path} must contain a list at {model}.{precision}.') from exc
    if (not isinstance(selected, list) or not selected
            or any(type(i) is not int or not 0 <= i < n for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(f'{path}: {model}.{precision} must contain unique integer IDs in [0, {n}).')
    return selected


def calibrate_preselected(logits, token_ids, monitored, k):
    logits = np.asarray(logits, dtype=np.float64)
    if (logits.shape != token_ids.shape or logits.ndim != 3 or logits.shape[2] != 3
            or len(logits) != len(monitored) or logits.shape[1] < 2):
        raise ValueError('Expected aligned [preselected IDs, repeats >= 2, 3] observations.')
    if not np.isfinite(logits).all() or not (np.isfinite(k) and k >= 0):
        raise ValueError('Calibration requires finite logits and a finite, nonnegative k.')

    stable = np.all(token_ids == token_ids[:, :1, :], axis=(1, 2))
    minimum, maximum = logits.min(axis=1), logits.max(axis=1)
    mean, std = logits.mean(axis=1), logits.std(axis=1, ddof=0)
    lower, upper = minimum - k * std, maximum + k * std
    entries, unstable = [], []
    for i, prompt_id in enumerate(monitored):
        if stable[i]:
            entries.append({'id': prompt_id, 'token_ids': token_ids[i, 0].tolist(),
                            'lower': lower[i].tolist(), 'upper': upper[i].tolist(),
                            'clean_min': minimum[i].tolist(), 'clean_max': maximum[i].tolist(),
                            'clean_mean': mean[i].tolist(), 'clean_std': std[i].tolist()})
            continue
        ranks = []
        for rank, observations in enumerate(token_ids[i].T, start=1):
            variants = np.unique(observations)
            if len(variants) > 1:
                ranks.append({'rank': rank, 'first_token_id': int(observations[0]),
                              'variants': [{'token_id': int(token),
                                            'repeats': (np.flatnonzero(observations == token) + 1).tolist()}
                                           for token in variants]})
        unstable.append({'id': prompt_id, 'changed_ranks': ranks})
    return entries, unstable


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument('--prompts', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--selected-ids', type=Path, help='Preselected prompt JSON keyed by model and precision.')
    p.add_argument('--num-prompts', type=int, default=1000)
    p.add_argument('--repeat', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--clean-seed', type=int, default=20260909)
    p.add_argument('--schedule-candidates', type=int, default=16)
    p.add_argument('--mean-fraction', type=float, default=0.70)
    p.add_argument('--std-fraction', type=float, default=0.30)
    p.add_argument('--k', type=float, default=0.5)
    p.add_argument('--max-input-length', type=int, help='Default: BF16 1024, INT8 unlimited. Use 0 for unlimited.')
    args = p.parse_args()
    if args.repeat < 2 or (args.max_input_length is not None and args.max_input_length < 0):
        p.error('At least two repeats and a nonnegative input length are required.')
    output = args.output or reference_dir(args)
    preselected = args.selected_ids is not None
    if preselected and args.output is None:
        output = output.parents[2] / 'quick_reproduction' / args.model / args.precision / 'reference'
    model_path = resolve_model(args)
    prompt_path = resolve_prompts(args.prompts)
    if preselected and args.num_prompts != 1000:
        p.error('--selected-ids requires the full 1000-prompt batching pool.')
    prompts = load_prompts(prompt_path, args.num_prompts)
    monitored = list(range(len(prompts)))
    if preselected:
        try:
            monitored = load_selected_ids(args.selected_ids, args.model, args.precision, len(prompts))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        if not (np.isfinite(args.k) and args.k >= 0):
            p.error('--k must be finite and nonnegative.')
    max_length = args.max_input_length if args.max_input_length is not None else (1024 if args.precision == 'bf16' else 0)
    max_length = max_length or None
    if output.exists():
        raise FileExistsError(f'{output} already exists. Use --output with a new directory to avoid mixing experiments.')
    schedules, _, _ = build_schedule(args.num_prompts, args.repeat, args.batch_size, args.clean_seed, args.schedule_candidates)
    output.mkdir(parents=True, exist_ok=False)
    print(f'Calibration: {args.model} {args.precision}; output={output}', flush=True)
    model, tokenizer = load_model(model_path, args.precision, args.gpu, args.clean_seed)
    encoded = encode_prompts(tokenizer, prompts, max_length)
    logits, ids, forwards = collect(model, tokenizer, encoded, schedules, monitored)
    ref = {
        'schema_version': 1, 'model': args.model, 'precision': args.precision, 'model_path': str(model_path),
        'num_prompts': len(prompts), 'repeat': args.repeat, 'batch_size': args.batch_size,
        'clean_seed': args.clean_seed, 'schedule_candidates': args.schedule_candidates,
        'max_input_length': max_length, 'prompt_digest': prompt_digest(prompts), 'runtime': runtime_versions(),
        'k': args.k, 'batch_forwards': forwards}
    if preselected:
        entries, unstable = calibrate_preselected(logits, ids, monitored, args.k)
        unstable_ids = [entry['id'] for entry in unstable]
        ref.update(selection_mode='preselected', preselected_prompt_ids=monitored,
                   preselected_count=len(monitored), unstable_prompt_ids=unstable_ids, unstable_prompts=unstable,
                   stable_retention_fraction=len(entries) / len(monitored), top3_stable_count=len(entries),
                   selected_ids_source=str(args.selected_ids.resolve()))
        print(f'Unstable preselected IDs: {unstable_ids}')
    else:
        selected, mean_thr, std_thr, stable, lower, upper = screen_prompts(
            logits, ids, args.mean_fraction, args.std_fraction, args.k)
        ref.update(mean_fraction=args.mean_fraction, std_fraction=args.std_fraction, mean_threshold=mean_thr,
                   std_threshold=std_thr, top3_stable_count=int(stable.sum()))
        entries = [{'id': int(i), 'token_ids': ids[i, 0].tolist(),
                    'lower': lower[i].tolist(), 'upper': upper[i].tolist()} for i in selected]

    selected = [entry['id'] for entry in entries]
    ref.update(selected_count=len(selected), selected=entries)
    write_json(output / 'reference.json', ref)
    print(f'Selected {len(selected)}/{len(monitored)} prompts: {selected}')
    print(f'Saved: {output / "reference.json"}')
    if not len(selected):
        print('No qualifying probes. Do not use this reference for detection.')


if __name__ == '__main__':
    main()
