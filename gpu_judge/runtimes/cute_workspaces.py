"""Workspace and constexpr metadata for authored multi-kernel CuTe programs."""

from __future__ import annotations

import ast
from typing import Any, Mapping, Sequence


def constexpr_parameter_names(source: str) -> frozenset[str]:
    """Return solve parameters explicitly specialized with Constexpr."""
    tree = ast.parse(source, filename="<cute_solution>", mode="exec")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != "solve":
            continue
        names: set[str] = set()
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            annotation = argument.annotation
            if annotation is None:
                continue
            rendered = ast.unparse(annotation)
            if rendered == "cutlass.Constexpr" or rendered.startswith("cutlass.Constexpr["):
                names.add(argument.arg)
        return frozenset(names)
    return frozenset()


def _attention_elements(task_id: str, params: Mapping[str, Any]) -> int:
    if task_id in {
        "dense_attention", "causal_attention", "sliding_attention",
        "alibi_attention", "decayed_causal_attention", "sink_augmented_attention",
    }:
        seq = int(params.get("seq", 1))
        return seq * seq
    if task_id == "grouped_query_attention":
        return int(params["heads"]) * int(params["seq"]) ** 2
    if task_id in {"multihead_attention", "multihead_cross_attention"}:
        return int(params["heads"]) * int(params["queries"]) * int(params["keys"])
    if task_id == "quantized_cache_attention":
        return int(params["seq"])
    if task_id == "kernelized_attention":
        return int(params["dim"]) * int(params["value_dim"])
    return 1


def workspace_elements(
    task_id: str | None,
    name: str,
    case: Mapping[str, Any],
) -> int:
    """Size a runner-owned device workspace for an authored model program."""
    params = case["params"]
    public_lengths = [len(values) for values in case["buffers"].values()]
    base = max([1, *public_lengths])

    if task_id == "integer_matrix_power":
        return int(params["n"]) ** 2
    if task_id in {"parallel_sort", "top_k", "unsigned_radix_sort"}:
        n = max(1, int(params["n"]))
        return 1 << (n - 1).bit_length()
    if task_id in {
        "inclusive_scan", "exclusive_scan", "stream_compaction",
        "segmented_exclusive_scan", "fft1d", "nucleus_filter",
    }:
        return max(1, int(params["n"]))
    if task_id == "merge_sorted_buffers":
        return int(params["m"]) + int(params["n"])
    if task_id == "dft2d":
        return int(params["rows"]) * int(params["cols"])
    if task_id == "grid_shortest_path":
        return int(params["rows"]) * int(params["cols"])
    if task_id == "all_pairs_paths":
        return int(params["n"]) ** 2
    if task_id in {
        "row_softmax", "layer_norm", "rms_norm", "residual_rms_fusion",
    }:
        return int(params["rows"])
    if task_id in {
        "dense_attention", "causal_attention", "sliding_attention",
        "alibi_attention", "grouped_query_attention", "decayed_causal_attention",
        "quantized_cache_attention", "sink_augmented_attention",
        "multihead_attention", "multihead_cross_attention", "kernelized_attention",
    }:
        if name == "scratch_scores":
            return _attention_elements(task_id, params)
        if name in {"scratch_max", "scratch_sum"}:
            if task_id in {"grouped_query_attention"}:
                return int(params["heads"]) * int(params["seq"])
            if task_id in {"multihead_attention", "multihead_cross_attention"}:
                return int(params["heads"]) * int(params["queries"])
            if task_id == "quantized_cache_attention":
                return 1
            return int(params.get("seq", 1))
        if name == "scratch_summary":
            return int(params["dim"]) * int(params["value_dim"])
        if name == "scratch_key_sum":
            return int(params["dim"])
        return base
    if task_id == "least_squares_fit" and name == "scratch_stats":
        return 4
    if task_id == "swiglu_mlp":
        return max(base, int(params["batch"]) * int(params["hidden"]))
    if task_id == "low_rank_adapter":
        return max(base, int(params["batch"]) * int(params["rank"]))
    if task_id in {"transformer_residual_block", "gated_transformer_block"}:
        if name == "scratch_stats":
            factor = 2 if task_id == "transformer_residual_block" else 1
            return factor * int(params["rows"])
        return int(params["rows"]) * int(params["dim"])
    return base


def workspace_names(parameter_names: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in parameter_names if name.startswith("scratch_"))


def workspace_is_integer(name: str, case: Mapping[str, Any]) -> bool:
    integer_tokens = (
        "flag", "index", "rank", "count", "queue", "offset", "carry",
    )
    if any(token in name for token in integer_tokens):
        return True
    output = case["buffers"].get("out")
    if output:
        return isinstance(output[0], (int, bool))
    return False


__all__ = [
    "constexpr_parameter_names",
    "workspace_elements",
    "workspace_is_integer",
    "workspace_names",
]
