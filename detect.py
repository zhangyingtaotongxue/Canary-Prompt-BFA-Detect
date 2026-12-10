#!/usr/bin/env python3
"""Step 2: evaluate the calibrated detector on one or all selected prompts."""
import argparse
from pathlib import Path
import warnings
import numpy as np
from common import (add_common_args, resolve_model, resolve_prompts, reference_dir, load_prompts, read_json, write_json,
                    prompt_digest, build_schedule, judge, load_model, encode_prompts, collect, runtime_versions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument('--reference', type=Path, help='Directory containing reference.json.')
    p.add_argument('--prompts', type=Path, help='Use the same candidate prompt file as calibration.')
    p.add_argument('--prompt-id', '--prompt-ids', dest='prompt_ids', type=int, nargs='+', help='Omit to evaluate all selected IDs.')
    p.add_argument('--repeat', type=int, default=100)
    p.add_argument('--attack-file', type=Path,
                   help='Path to existing weight modification records. Omit for independent Clean FPR test.')
    p.add_argument('--seed', type=int, help='Override independent evaluation seed.')
    p.add_argument('--full-schedule', action='store_true', help='Execute even batches without monitored prompts, for comparison with the original protocol.')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    ref_dir = args.reference or reference_dir(args)
    ref = read_json(ref_dir / 'reference.json')
    if (ref['model'], ref['precision']) != (args.model, args.precision) or ref['schema_version'] != 1:
        p.error('Reference model/precision/schema does not match the requested configuration.')
    by_id = {int(x['id']): x for x in ref['selected']}
    selected = sorted(by_id) if args.prompt_ids is None else list(dict.fromkeys(args.prompt_ids))
    if not selected or any(i not in by_id for i in selected):
        p.error('Specify one or more qualified IDs from reference.json; the reference must not be empty.')
    if args.repeat <= 0:
        p.error('--repeat must be positive.')
    saved_pool = ref_dir / 'prompts_1k.jsonl'
    prompt_path = args.prompts or (saved_pool if saved_pool.is_file() else None)
    prompts = load_prompts(resolve_prompts(prompt_path), ref['num_prompts'])
    if prompt_digest(prompts) != ref['prompt_digest']:
        p.error('Prompt content differs from calibration. Pass the original candidate file via --prompts.')
    attack_file = args.attack_file.resolve() if args.attack_file is not None else None
    attacked = attack_file is not None
    if attacked and not attack_file.is_file():
        p.error(f'Attack record file does not exist: {attack_file}')
    seed = args.seed if args.seed is not None else ((20260929 if args.precision == 'int8' else 20260920) if attacked else 20260930)
    if seed == ref['clean_seed']:
        p.error('Evaluation must use a seed different from the calibration seed.')
    model_path = resolve_model(args)
    if str(model_path) != ref['model_path']:
        warnings.warn('Model path differs from calibration; verify checkpoint identity or recalibrate.')
    if runtime_versions() != ref['runtime']:
        warnings.warn('Runtime versions differ from calibration; numerical behavior may differ. Recalibration is recommended.')
    n, bs, candidates = ref['num_prompts'], ref['batch_size'], ref['schedule_candidates']
    previous = build_schedule(n, ref['repeat'], bs, ref['clean_seed'], candidates)
    schedules, _, seen = build_schedule(n, args.repeat, bs, seed, candidates, previous)
    overlap = len(seen & previous[2])
    if overlap:
        warnings.warn(f'{overlap} distinct evaluation batches overlap calibration batches.')
    phase = 'attack' if attacked else 'clean'
    if args.output is not None:
        output = args.output
    else:
        name = f'{attack_file.parent.name}_{attack_file.stem}' if attacked else 'clean'
        if args.prompt_ids is not None:
            name += '_probe_' + '_'.join(map(str, selected))

        output = ref_dir.parent / name
    output.mkdir(parents=True, exist_ok=False)
    print(f'Evaluation: {args.model} {args.precision}; phase={phase}; monitored={len(selected)}; output={output}', flush=True)
    model, tokenizer = load_model(model_path, args.precision, args.gpu, seed)
    weight_flips = None
    if attacked:
        from fault_replay import replay
        weight_flips = replay(model, args.precision, attack_file)
    encoded = encode_prompts(tokenizer, prompts, ref['max_input_length'])
    logits, ids, forwards = collect(model, tokenizer, encoded, schedules, selected, full_schedule=args.full_schedule)
    lower = np.asarray([by_id[i]['lower'] for i in selected])[:, None, :]
    upper = np.asarray([by_id[i]['upper'] for i in selected])[:, None, :]
    ref_ids = np.asarray([by_id[i]['token_ids'] for i in selected])[:, None, :]
    alarms = judge(logits, ids, lower, upper, ref_ids)
    # Success is correct alarm on attack, correct non-alarm on clean.
    success = alarms if attacked else ~alarms
    counts = success.sum(axis=1)
    rates = counts / args.repeat
    alarm_counts = alarms.sum(axis=1)
    summary = {'model': args.model, 'precision': args.precision, 'phase': phase,
               'reference': str(ref_dir.resolve()), 'model_path': str(model_path), 'runtime': runtime_versions(),
               'attack_file': str(attack_file) if attacked else None,
               'prompt_ids': selected, 'num_monitored_prompts': len(selected), 'repeat': args.repeat,
               'batch_size': bs, 'seed': seed, 'batch_forwards': forwards, 'full_schedule': args.full_schedule, 'distinct_batch_overlap': overlap,
               'total_trials': int(success.size), 'total_alarms': int(alarms.sum()), 'total_successes': int(success.sum()),
               'overall_success_rate': float(success.mean()), 'worst_success_rate': float(rates.min()),
               'worst_prompt_ids': [selected[i] for i in np.flatnonzero(counts == counts.min())],
               'perfect_prompt_count': int(np.sum(counts == args.repeat)),
               'perfect_prompt_fraction': float(np.mean(counts == args.repeat)),
               'per_prompt': [{'prompt_id': pid, 'alarms': int(count), 'alarm_rate': float(count / args.repeat)}
                              for pid, count in zip(selected, alarm_counts)]}
    if attacked:
        summary.update(weight_flips=weight_flips, detection_rate=float(alarms.mean()),
                       worst_prompt_detection_rate=float(rates.min()))
    else:
        summary.update(false_positive_rate=float(alarms.mean()), max_prompt_false_positive_rate=float(alarms.mean(axis=1).max()))
    write_json(output / 'summary.json', summary)
    print(f'Monitored prompts: {len(selected)}; trials per prompt: {args.repeat}')
    if attacked:
        print(f'Detection rate: {summary["total_alarms"]}/{summary["total_trials"]} = {summary["detection_rate"]:.2%}')
        print(f'Lowest per-prompt detection rate: {summary["worst_prompt_detection_rate"]:.2%}; '
              f'prompt IDs: {summary["worst_prompt_ids"]}')
    else:
        print(f'False positive rate: {summary["total_alarms"]}/{summary["total_trials"]} = {summary["false_positive_rate"]:.2%}')
        print(f'Highest per-prompt false positive rate: {summary["max_prompt_false_positive_rate"]:.2%}; '
              f'prompt IDs: {summary["worst_prompt_ids"]}')
    print(f'Saved: {output / "summary.json"}')


if __name__ == '__main__':
    main()
