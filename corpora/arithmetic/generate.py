#!/usr/bin/env python3
"""Generate a CC0 arithmetic corpus as JSONL.
Each line: {"id": int, "op": "add|sub|mul|div", "a": int, "b": int,
"question": str, "answer": number, "digits": int}.

Covers addition, subtraction, multiplication, and exact-division (integer
quotient, no remainder) at digit-length 1 through 6, so difficulty scales.
Deterministic given SEED so the corpus is reproducible.
"""
import json
import random

SEED = 20260818
OUT_PATH = "arithmetic_problems.jsonl"
DIGIT_LEVELS = [1, 2, 3, 4, 5, 6]
PER_OP_PER_LEVEL = 25  # 4 ops * 6 levels * 25 = 600 problems

random.seed(SEED)


def rand_n_digit(rng, digits):
    lo = 10 ** (digits - 1) if digits > 1 else 0
    hi = 10 ** digits - 1
    return rng.randint(lo, hi)


def make_add(rng, digits):
    a = rand_n_digit(rng, digits)
    b = rand_n_digit(rng, digits)
    return a, b, a + b


def make_sub(rng, digits):
    a = rand_n_digit(rng, digits)
    b = rand_n_digit(rng, digits)
    if b > a:
        a, b = b, a
    return a, b, a - b


def make_mul(rng, digits):
    # keep operands roughly half the digit-level so products stay legible
    half = max(1, digits // 2 + 1)
    a = rand_n_digit(rng, half)
    b = rand_n_digit(rng, half)
    return a, b, a * b


def make_div(rng, digits):
    # build an exact division: quotient * b = a, no remainder
    half = max(1, digits // 2 + 1)
    b = rand_n_digit(rng, half)
    if b == 0:
        b = 1
    q = rand_n_digit(rng, half)
    a = b * q
    return a, b, q


OPS = {
    "add": (make_add, "{a} + {b}"),
    "sub": (make_sub, "{a} - {b}"),
    "mul": (make_mul, "{a} * {b}"),
    "div": (make_div, "{a} / {b}"),
}


def main():
    rng = random.Random(SEED)
    rows = []
    rid = 1
    for digits in DIGIT_LEVELS:
        for op, (fn, template) in OPS.items():
            for _ in range(PER_OP_PER_LEVEL):
                a, b, answer = fn(rng, digits)
                rec = {
                    "id": rid,
                    "op": op,
                    "a": a,
                    "b": b,
                    "question": template.format(a=a, b=b) + " = ?",
                    "answer": answer,
                    "digits": digits,
                }
                rows.append(rec)
                rid += 1

    rng.shuffle(rows)
    for i, rec in enumerate(rows, start=1):
        rec["id"] = i

    with open(OUT_PATH, "w") as f:
        for rec in rows:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    print(f"wrote {len(rows)} problems to {OUT_PATH}")


if __name__ == "__main__":
    main()
