"""Measures how fast this machine runs the lab model.

Laptops differ a lot, so raw seconds are not comparable between teams. Before
each run the harness times a fixed workload (about 1,000 prompt tokens and 128
generated tokens) and later rescales your times to a reference machine:

    normalized_time = raw_time * (reference_calib_seconds / your_calib_seconds)

Each repetition starts with a different line, so Ollama's prompt cache cannot
skip the prompt and make the machine look faster than it is.
"""

from __future__ import annotations

import platform
import subprocess
import time

from . import config
from .llm import _post

_SENTENCES = [
    "The archive stored records of every shipment that crossed the northern pass.",
    "Each record listed the cargo, the date, the weight and the name of the carrier.",
    "Clerks copied the records twice so that a fire could not destroy the only copy.",
    "In winter the pass closed and the clerks spent the months reconciling ledgers.",
    "Discrepancies were marked in red ink and reported to the regional office.",
    "Most discrepancies came from carriers who rounded weights to the nearest ten.",
]


def _workload(rep: int) -> str:
    lines = [f"Calibration run {rep} at {time.time():.6f}."]
    i = 0
    while len(" ".join(lines).split()) < 750:  # roughly 1,000 tokens
        lines.append(f"({i}) {_SENTENCES[i % len(_SENTENCES)]}")
        i += 1
    lines.append("Summarise the text above in about one hundred words.")
    return "\n".join(lines)


def _one(rep: int) -> dict:
    t0 = time.perf_counter()
    data = _post(
        "/api/chat",
        {
            "model": config.MODEL,
            "messages": [{"role": "user", "content": _workload(rep)}],
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "seed": config.SEED,
                "num_ctx": config.NUM_CTX,
                "num_predict": 128,
            },
        },
    )
    seconds = time.perf_counter() - t0
    pe, pd = data.get("prompt_eval_count", 0), data.get("prompt_eval_duration", 1) / 1e9
    ge, gd = data.get("eval_count", 0), data.get("eval_duration", 1) / 1e9
    return {
        "seconds": seconds,
        "prompt_tokens": pe,
        "completion_tokens": ge,
        "prefill_tok_per_s": pe / pd if pd else 0.0,
        "decode_tok_per_s": ge / gd if gd else 0.0,
    }


def hardware() -> str:
    machine = platform.machine()
    cpu = platform.processor() or ""
    mem_gb = None
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
        elif platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                mem_gb = int(f.readline().split()[1]) / 2**20
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
    except Exception:
        pass
    mem = f", {mem_gb:.0f} GB RAM" if mem_gb else ""
    return f"{platform.system()} {machine}, {cpu}{mem}".strip()


def calibrate(reps: int = 3) -> dict:
    _one(-1)  # load the model into memory; not timed
    runs = [_one(r) for r in range(reps)]
    best = min(runs, key=lambda r: r["seconds"])
    return {
        "calib_seconds": round(best["seconds"], 3),
        "prefill_tok_per_s": round(best["prefill_tok_per_s"], 1),
        "decode_tok_per_s": round(best["decode_tok_per_s"], 1),
        "runs": [round(r["seconds"], 3) for r in runs],
        "hardware": hardware(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(calibrate(), indent=2))
