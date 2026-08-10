"""Cosine LR Scheduler with Warmup task."""

TASK = {
    "title": "Cosine LR Scheduler with Warmup",
    "difficulty": "Medium",
    "function_name": "cosine_lr_schedule",
    "explanation": """Implement a scalar learning-rate schedule with a linear warmup followed by smooth cosine decay.

**Function contract**
- `step`: current non-negative integer step. Values at or beyond `total_steps` should return `min_lr`.
- `total_steps`: positive integer giving the schedule endpoint.
- `warmup_steps`: integer satisfying `0 <= warmup_steps < total_steps`. A value of zero disables warmup.
- `max_lr`: floating-point learning rate reached at the warmup boundary (or at step 0 when there is no warmup).
- `min_lr`: floating-point final learning rate, defaulting to `0.0`.
- Return one Python number representing the learning rate; no tensors or gradients are involved.

During warmup (`step < warmup_steps`), interpolate linearly from zero to `max_lr`. After warmup, map progress from 0 to 1 and use half a cosine wave to decay from `max_lr` to `min_lr`. For example, with `total_steps=100`, `warmup_steps=10`, `max_lr=0.001`, the values at steps 0, 10, and 100 are `0`, `0.001`, and `min_lr`.""",
    "hints": [
        "Handle the warmup branch first: for `step < warmup_steps`, return `max_lr * step / warmup_steps`. This branch is skipped safely when warmup is zero.",
        "After warmup, compute `progress = (step - warmup_steps) / (total_steps - warmup_steps)`, which moves from 0 to 1.",
        "`0.5 * (1 + cos(pi * progress))` starts at 1 and ends at 0. Scale it by `max_lr - min_lr`, then add `min_lr`.",
        "Return `min_lr` immediately when `step >= total_steps`, so calls beyond the planned schedule do not make the cosine rise again.",
    ],
    "examples": [
        {
            "title": "Linear warmup",
            "input": "[cosine_lr_schedule(step, total_steps=100, warmup_steps=10,\n    max_lr=0.001) for step in (0, 5, 10)]",
            "output": "[0.0, 0.0005, 0.001]",
            "explanation": "During the first ten steps, the learning rate rises linearly from zero. Halfway through warmup it is half of max_lr, and at the boundary it reaches max_lr.",
        },
        {
            "title": "Cosine midpoint without warmup",
            "input": "cosine_lr_schedule(step=50, total_steps=100, warmup_steps=0,\n    max_lr=0.01, min_lr=0.001)",
            "output": "0.0055",
            "explanation": "At halfway progress, cos(pi/2) is zero, so the learning rate is halfway between max_lr=0.01 and min_lr=0.001.",
        },
        {
            "title": "Calls after the endpoint",
            "input": "[cosine_lr_schedule(step, total_steps=100, warmup_steps=10,\n    max_lr=0.01, min_lr=0.0001) for step in (100, 150)]",
            "output": "[0.0001, 0.0001]",
            "explanation": "The schedule reaches min_lr at total_steps and stays there afterward instead of letting the cosine curve rise again.",
        },
    ],
    "hint": "Warmup: linear ramp from 0 to max_lr over warmup_steps. Then cosine decay: min_lr + 0.5*(max_lr-min_lr)*(1+cos(pi*progress)).",
    "tests": [
        {
            "name": "Start of warmup",
            "code": "\nlr = {fn}(step=0, total_steps=100, warmup_steps=10, max_lr=0.001, min_lr=0.0)\nassert abs(lr) < 1e-8, f'lr at step 0: {lr}'\n"
        },
        {
            "name": "End of warmup",
            "code": "\nlr = {fn}(step=10, total_steps=100, warmup_steps=10, max_lr=0.001)\nassert abs(lr - 0.001) < 1e-8, f'lr at warmup end: {lr}'\n"
        },
        {
            "name": "End of schedule",
            "code": "\nlr = {fn}(step=100, total_steps=100, warmup_steps=10, max_lr=0.001, min_lr=0.0001)\nassert abs(lr - 0.0001) < 1e-6, f'lr at end: {lr}'\n"
        },
        {
            "name": "Warmup is monotonically increasing",
            "code": "\nlrs = [{fn}(step=i, total_steps=100, warmup_steps=10, max_lr=0.001) for i in range(11)]\nfor i in range(len(lrs) - 1):\n    assert lrs[i] <= lrs[i+1] + 1e-10, f'Not increasing at step {i}'\n"
        },
        {
            "name": "Cosine shape",
            "code": "\nimport math\nlr = {fn}(step=55, total_steps=100, warmup_steps=10, max_lr=0.001, min_lr=0.0)\nprogress = (55 - 10) / (100 - 10)\nexpected = 0.5 * 0.001 * (1 + math.cos(math.pi * progress))\nassert abs(lr - expected) < 1e-8, f'{lr} vs {expected}'\n"
        },
        {
            "name": "Zero warmup starts at max LR",
            "code": "\nimport math\nstart = {fn}(step=0, total_steps=20, warmup_steps=0, max_lr=0.02, min_lr=0.002)\nmid = {fn}(step=10, total_steps=20, warmup_steps=0, max_lr=0.02, min_lr=0.002)\nassert abs(start - 0.02) < 1e-12, f'No-warmup start should be max_lr, got {start}'\nassert abs(mid - 0.011) < 1e-12, f'Expected midpoint 0.011, got {mid}'\n"
        },
        {
            "name": "Cosine decay is bounded and monotonic",
            "code": "\nvalues = [{fn}(step=i, total_steps=40, warmup_steps=5, max_lr=0.1, min_lr=0.01) for i in range(5, 41)]\nassert all(0.01 - 1e-12 <= lr <= 0.1 + 1e-12 for lr in values), 'Decay left [min_lr, max_lr] bounds'\nassert all(a >= b - 1e-12 for a, b in zip(values, values[1:])), 'Cosine phase must be non-increasing'\n"
        },
        {
            "name": "Steps past endpoint stay at min LR",
            "code": "\nfor step in (50, 51, 75, 1000):\n    lr = {fn}(step=step, total_steps=50, warmup_steps=5, max_lr=0.2, min_lr=0.03)\n    assert abs(lr - 0.03) < 1e-12, f'Step {step}: expected 0.03, got {lr}'\n"
        }
    ]
}
