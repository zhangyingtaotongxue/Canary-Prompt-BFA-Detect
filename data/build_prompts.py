#!/usr/bin/env python3
"""Sample a candidate prompt pool from the pinned MMLU test split."""
import argparse
import json
import random
from pathlib import Path
from urllib.request import urlopen


MMLU_REVISION = 'c30699e8356da336a370243923dbaf21066bb9fe'
MMLU_TEST_URL = (f'https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}'
                 '/all/test-00000-of-00001.parquet')
COLUMNS = ('subject', 'question', 'choices', 'answer')


def load_test_rows(parquet_file):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit('Install the dataset builder dependency with: python -m pip install pyarrow==19.0.1') from exc

    source = parquet_file
    if source is None:
        with urlopen(MMLU_TEST_URL, timeout=60) as response:
            source = pa.BufferReader(response.read())
    return pq.read_table(source, columns=list(COLUMNS)).to_pylist()


def sample_prompts(rows, count, seed):
    indices = random.Random(seed).sample(range(len(rows)), count)
    prompts = []
    for prompt_id, source_id in enumerate(indices):
        example = rows[source_id]
        choices, answer = example['choices'], example['answer']
        if len(choices) != 4 or type(answer) is not int or not 0 <= answer < 4:
            raise ValueError(f'Invalid choices or answer in MMLU row {source_id}.')
        prompts.append({'id': prompt_id, 'subject': f'{example["subject"]}_test',
                        'question': example['question'], **dict(zip('ABCD', choices)),
                        'answer': 'ABCD'[answer]})
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=1000, help='Number of prompts to sample without replacement.')
    parser.add_argument('--seed', type=int, default=42, help='Sampling seed.')
    parser.add_argument('--output', type=Path, required=True, help='New candidate pool JSONL file.')
    parser.add_argument('--mmlu-test', type=Path, help='Use a local copy of the MMLU test Parquet file.')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive.')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    rows = load_test_rows(args.mmlu_test)
    if args.count > len(rows):
        parser.error(f'--count cannot exceed the {len(rows)} available test rows.')
    prompts = sample_prompts(rows, args.count, args.seed)
    content = ''.join(json.dumps(prompt, ensure_ascii=False) + '\n' for prompt in prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        output.write(content)
    print(f'Saved {len(prompts)} prompts to {args.output} (seed {args.seed}).')


if __name__ == '__main__':
    main()
