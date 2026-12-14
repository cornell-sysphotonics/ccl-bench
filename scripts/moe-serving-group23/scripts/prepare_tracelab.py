
"""Convert TraceLab invocations into a vLLM custom dataset."""

import argparse
import gzip
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-prompts", type=int, default=500)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    return parser.parse_args()


def load_requests(path, max_model_len):
    requests = []
    valid = 0

    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)

            input_len = row.get("input_tokens_total")
            output_len = row.get("output_tokens")

            if not isinstance(input_len, int):
                continue
            if not isinstance(output_len, int):
                continue
            if input_len < 4 or output_len < 4:
                continue

            valid += 1

            if input_len + output_len > max_model_len:
                continue

            requests.append((input_len, output_len))

    print(f"Valid requests: {valid}")
    print(f"Requests after filtering: {len(requests)}")
    print(f"Excluded by context limit: {valid - len(requests)}")

    return requests


def make_prompt(tokenizer, input_len, rng):
    # Use synthetic text and verify the actual tokenizer length.
    words = [
        " code", " function", " return", " value",
        " file", " data", " test", " result",
        " import", " class", " variable", " method",
        " request", " response", " error", " output",
    ]

    # Keep words that encode into exactly one token.
    words = [
        w for w in words
        if len(tokenizer.encode(
            w, add_special_tokens=False
        )) == 1
    ]

    if not words:
        raise RuntimeError("No suitable synthetic tokens")

    for _ in range(20):
        prompt = "".join(rng.choices(words, k=input_len))

        actual_len = len(
            tokenizer.encode(prompt, add_special_tokens=False)
        )

        if actual_len == input_len:
            return prompt

    raise RuntimeError(
        f"Could not construct prompt of length {input_len}"
    )


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    requests = load_requests(
        args.input,
        args.max_model_len
    )

    if len(requests) < args.num_prompts:
        raise ValueError("Not enough eligible TraceLab requests")

    sampled = rng.sample(requests, args.num_prompts)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w") as f:
        for input_len, output_len in sampled:
            prompt = make_prompt(tokenizer, input_len, rng)

            record = {
                "prompt": prompt,
                "output_tokens": output_len,
                "input_tokens": input_len,
            }

            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(sampled)} requests to {output}")
    print(f"Total input tokens: {sum(i for i, o in sampled)}")
    print(f"Total output tokens: {sum(o for i, o in sampled)}")


if __name__ == "__main__":
    main()
