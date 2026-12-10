# Canary-Prompt-BFA-Detect

This repository provides an implementation for detecting stealthy bit-flip attacks (BFAs) against large language models under benign numerical uncertainty. The method monitors the top-3 logits and their corresponding token IDs at the first generation position. A token ID change, a logit outside its reference interval, or a non-finite logit triggers an alarm.

## 1. Experimental Environment

The paper reports NVIDIA RTX 4080 SUPER with 32 GB of GPU memory for the Llama and Qwen experiments, and NVIDIA RTX 3090 with 48 GB for the DeepSeek experiments.

The pinned environment uses Python 3.11 on Linux x86-64 with CUDA. Dependencies are specified in `requirements.txt`.

Run the following commands from the repository root to install the dependencies:

```bash
python3.11 -m venv llm
source llm/bin/activate
python -m pip install -r requirements.txt
```

The following three large language models are supported in both INT8 and BF16 precision.

| Model | Download | `--model` |
|---|---|---|
| Llama-3.1-8B-Instruct | [Hugging Face](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) | `llama` |
| Qwen3-8B | [Hugging Face](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | `qwen` |
| DeepSeek-R1-Distill-Qwen-14B | [Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B/tree/1df8507178afcc1bef68cd8c393f61a886323761) | `deepseek` |

After downloading the corresponding model, specify its local directory using `--model-path`.

The Llama checkpoint verified for this reproduction is [ModelScope revision `d02f94ee4a1a317d00309c1a9019f89428034720`](https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct). Use this checkpoint if the Hugging Face checkpoint fails the original weight value checks for the attack records.

## 2. Experimental Reproduction

The implementation mainly consists of two scripts:

- `select_prompts.py`: Selects detection prompts and establishes reference token IDs and logit intervals.
- `detect.py`: Performs anomaly detection and evaluates the false positive rate on clean models and the detection rate on attacked models.

The following instructions use Qwen3-8B in INT8 precision as an example. Run the commands in the same shell from the repository root. First, set the local model directory.

```bash
MODEL_PATH=./models/Qwen3-8B
```

### 2.1 Quick Reproduction

To reduce reproduction costs, preselected prompt IDs are provided in `data/paper_selected_prompt_ids.json`.

Quick reproduction bypasses the full prompt selection process and only requires stability verification and reference interval construction for the preselected prompts. Dynamic batching still uses the entire candidate prompt pool provided in the repository.

**Step 1: Reference Calibration**

```bash
RESULT_DIR=./results/quick_reproduction/qwen/int8

python select_prompts.py \
    --model qwen \
    --precision int8 \
    --model-path "$MODEL_PATH" \
    --selected-ids data/paper_selected_prompt_ids.json \
    --output "$RESULT_DIR/reference"
```

**Step 2: False Positive Evaluation**

Perform independent inference trials on the clean model to evaluate the false positive rate.

```bash
python detect.py \
    --model qwen \
    --precision int8 \
    --model-path "$MODEL_PATH" \
    --reference "$RESULT_DIR/reference" \
    --output "$RESULT_DIR/clean"
```

**Step 3: Attack Detection Evaluation**

Specify the attack record to evaluate the detection rate on the attacked model. The following example uses instance A of TFL-INT8.

```bash
python detect.py \
    --model qwen \
    --precision int8 \
    --model-path "$MODEL_PATH" \
    --reference "$RESULT_DIR/reference" \
    --attack-file ./attack_records/qwen/tfl_int8/flips_a.jsonl \
    --output "$RESULT_DIR/tfl_a"
```

The repository provides two attack instances (A and B) for each of the three models under SilentStriker-INT8, TFL-INT8, and TFL-BF16.

Different attack instances sharing the same clean model checkpoint, precision, and experimental environment can reuse the established reference intervals. Only the attack record path and output directory need to be changed. For another model or precision, set `--model` and `--precision` and use the matching checkpoint, reference, and attack record.

### 2.2 Full Reproduction

Full reproduction starts with the 1,000 MMLU candidate prompts provided in the repository. Detection prompts are selected based on a high mean and low standard deviation of the top-1 logit, as well as the stability of the top-3 token IDs. Reference intervals are then constructed for the selected prompts.

```bash
RESULT_DIR=./results/qwen/int8

python select_prompts.py \
    --model qwen \
    --precision int8 \
    --model-path "$MODEL_PATH" \
    --output "$RESULT_DIR/reference"
```

After prompt selection and reference calibration, keep the current `RESULT_DIR` unchanged and follow Steps 2 and 3 in Section 2.1 to evaluate the false positive rate and attack detection rate.

**Custom Candidate Prompt Pool**

To use a different candidate prompt pool, run `data/build_prompts.py` to sample prompts from the MMLU dataset. Choose a count divisible by the batch size, which defaults to eight. The following example constructs a pool of 3,000 candidate prompts.

```bash
python -m pip install pyarrow==19.0.1

python data/build_prompts.py \
    --count 3000 \
    --seed 42 \
    --output ./results/prompt_pools/mmlu_test_3000.jsonl
```

Perform prompt selection using the newly constructed candidate pool:

```bash
RESULT_DIR=./results/custom/qwen/int8

python select_prompts.py \
    --model qwen \
    --precision int8 \
    --model-path "$MODEL_PATH" \
    --num-prompts 3000 \
    --prompts ./results/prompt_pools/mmlu_test_3000.jsonl \
    --output "$RESULT_DIR/reference"
```

Both the prompt selection and detection scripts use the 1,000 candidate prompts provided in the repository by default. When using a custom candidate pool, specify the same prompt file through `--prompts` in both scripts and use the corresponding reference directory. The preselected prompt IDs from the paper are only applicable to their corresponding candidate pool.

## 3. Results and Reproducibility Notes

Calibration results are saved in `reference.json`, and evaluation results are saved in `summary.json`. Clean model evaluation reports the overall false positive rate, maximum per-prompt false positive rate, and individual false positive rates for each prompt. Attack detection evaluation reports the overall detection rate, minimum per-prompt detection rate, and individual detection rates for each prompt.

Due to benign numerical uncertainty, prompt selection results, reference intervals, and detection performance may vary across hardware platforms, software environments, and dynamic batching conditions. Therefore, recalibration in the actual execution environment is recommended.

Quick reproduction retains only prompts that satisfy the token ID stability requirement during calibration in the current environment. Detection performance is evaluated on this retained prompt set. Separate output directories should be used for different experiments to avoid overwriting existing results.

The bundled candidate prompts were checked against the pinned MMLU test split. The historical mapping from paper IDs to prompt text remains unverified. [MMLU source](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [MMLU license](data/LICENSE-MMLU)
