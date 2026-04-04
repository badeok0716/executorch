from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from executorch.backends.qualcomm.quantizer.quant_recipe import (
    QuantGranularity,
    QuantRecipe,
)
from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
from executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe import (
    PURE_PG64_BLOCK_SIZE,
    StaticLLMQuantRecipe,
)
from torchao.quantization.pt2e import MinMaxObserver

PRECISION_ALIASES = {
    "w4a16": "w4a16",
    "w4a8": "w4a8",
    "w8a8": "w8a8",
}

GRANULARITY_ALIASES = {
    "per_tensor": "per_tensor",
    "per-tensor": "per_tensor",
    "tensor": "per_tensor",
    "per_column": "per_column",
    "per-column": "per_column",
    "per_channel": "per_column",
    "per-channel": "per_column",
    "column": "per_column",
    "channel": "per_column",
    "per_group_64": "per_group_64",
    "per-group-64": "per_group_64",
    "group_64": "per_group_64",
    "group-64": "per_group_64",
    "pg64": "per_group_64",
}

LABEL_ALIASES = {
    "w4a16": ("w4a16", "per_tensor"),
    "w4a16_pc": ("w4a16", "per_column"),
    "w4a16_pg64": ("w4a16", "per_group_64"),
    "w4a8": ("w4a8", "per_tensor"),
    "w4a8_pc": ("w4a8", "per_column"),
    "w4a8_pg64": ("w4a8", "per_group_64"),
    "w8a8": ("w8a8", "per_tensor"),
    "w8a8_pc": ("w8a8", "per_column"),
}


@dataclass(frozen=True)
class QuantTarget:
    precision: str
    granularity: str


@dataclass(frozen=True)
class QuantRule:
    patterns: tuple[str, ...]
    target: QuantTarget
    note: str
    priority: int


@dataclass(frozen=True)
class MixedQuantSpec:
    name: str
    default: QuantTarget
    rules: tuple[QuantRule, ...]
    source_path: str


def _normalize_precision(raw: str) -> str:
    key = raw.strip().lower()
    if key not in PRECISION_ALIASES:
        raise ValueError(
            f"Unsupported precision '{raw}'. Supported values: {sorted(PRECISION_ALIASES)}"
        )
    return PRECISION_ALIASES[key]


def _normalize_granularity(raw: str | None) -> str:
    if raw is None:
        return "per_tensor"
    key = raw.strip().lower()
    if key not in GRANULARITY_ALIASES:
        raise ValueError(
            "Unsupported granularity "
            f"'{raw}'. Supported values: {sorted(GRANULARITY_ALIASES)}"
        )
    return GRANULARITY_ALIASES[key]


def _parse_target(raw: dict[str, Any]) -> QuantTarget:
    if not isinstance(raw, dict):
        raise ValueError("Quant target must be an object")

    label = raw.get("label")
    precision = raw.get("precision")
    granularity = raw.get("granularity")

    if label is not None:
        if precision is not None or granularity is not None:
            raise ValueError(
                "Use either 'label' or ('precision', 'granularity') in one quant target"
            )
        try:
            precision, granularity = LABEL_ALIASES[label.strip().lower()]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported quant label '{label}'. Supported values: {sorted(LABEL_ALIASES)}"
            ) from exc

    if precision is None:
        raise ValueError("Quant target must provide 'label' or 'precision'")

    return QuantTarget(
        precision=_normalize_precision(str(precision)),
        granularity=_normalize_granularity(
            str(granularity) if granularity is not None else None
        ),
    )


def _parse_patterns(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        patterns = [raw]
    elif isinstance(raw, Iterable):
        patterns = list(raw)
    else:
        raise ValueError("'match' must be a string or a list of strings")

    if not patterns or any(not isinstance(pattern, str) or not pattern for pattern in patterns):
        raise ValueError("'match' must contain one or more non-empty regex strings")
    return tuple(patterns)


def load_mixed_quant_spec(spec_path: str) -> MixedQuantSpec:
    resolved_path = Path(spec_path).expanduser().resolve()
    data = json.loads(resolved_path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError("Quant spec JSON root must be an object")

    default_target = _parse_target(data.get("default", {}))
    raw_rules = data.get("rules", [])
    if not isinstance(raw_rules, list):
        raise ValueError("'rules' must be a list")

    rules: list[QuantRule] = []
    for index, raw_rule in enumerate(raw_rules):
        if not isinstance(raw_rule, dict):
            raise ValueError(f"Rule #{index} must be an object")
        if "match" not in raw_rule:
            raise ValueError(f"Rule #{index} must define 'match'")

        patterns = _parse_patterns(raw_rule["match"])
        target = _parse_target(raw_rule)
        priority = int(raw_rule.get("priority", len(raw_rules) - index))
        rules.append(
            QuantRule(
                patterns=patterns,
                target=target,
                note=str(raw_rule.get("note", f"mixed_quant_rule_{index}")),
                priority=priority,
            )
        )

    return MixedQuantSpec(
        name=str(data.get("name", resolved_path.stem)),
        default=default_target,
        rules=tuple(rules),
        source_path=str(resolved_path),
    )


def _get_quant_dtype(target: QuantTarget) -> QuantDtype:
    if target.granularity == "per_group_64":
        if target.precision == "w4a16":
            return QuantDtype.use_16a4w_block
        if target.precision == "w4a8":
            return QuantDtype.use_8a4w
        raise ValueError(
            f"Granularity '{target.granularity}' is not supported with precision '{target.precision}'"
        )

    if target.precision == "w4a16":
        return QuantDtype.use_16a4w
    if target.precision == "w4a8":
        return QuantDtype.use_8a4w
    if target.precision == "w8a8":
        return QuantDtype.use_8a8w
    raise ValueError(f"Unsupported precision '{target.precision}'")


def _get_granularity_kwargs(target: QuantTarget) -> tuple[QuantGranularity, dict[str, Any]]:
    if target.granularity == "per_tensor":
        return QuantGranularity.PER_TENSOR, {}
    if target.granularity == "per_column":
        return QuantGranularity.PER_CHANNEL, {}
    if target.granularity == "per_group_64":
        return QuantGranularity.PER_BLOCK, {"block_size": PURE_PG64_BLOCK_SIZE}
    raise ValueError(f"Unsupported granularity '{target.granularity}'")


class MixedPrecisionQuantRecipe(StaticLLMQuantRecipe):
    def __init__(self, spec: MixedQuantSpec, verbose: bool = False):
        self.spec = spec
        self.default_quant_dtype = _get_quant_dtype(spec.default)
        super().__init__()

        default_granularity, default_extra_kwargs = _get_granularity_kwargs(
            spec.default
        )
        self.recipe = QuantRecipe(
            self.default_quant_dtype,
            False,
            act_observer=MinMaxObserver,
            granularity=default_granularity,
            extra_kwargs=default_extra_kwargs,
            note=f"default:{spec.default.precision}/{spec.default.granularity}",
            verbose=verbose,
        )

        for rule in spec.rules:
            quant_dtype = _get_quant_dtype(rule.target)
            granularity, extra_kwargs = _get_granularity_kwargs(rule.target)
            self.recipe.add_regex(
                set(rule.patterns),
                quant_dtype,
                False,
                act_observer=MinMaxObserver,
                granularity=granularity,
                priority=rule.priority,
                note=rule.note,
                extra_kwargs=extra_kwargs,
            )


def clone_model_config_with_quant_spec(config, spec_path: str):
    spec = load_mixed_quant_spec(spec_path)
    config_copy = copy.copy(config)

    def mixed_quant_recipe_factory(verbose: bool = False):
        return MixedPrecisionQuantRecipe(spec, verbose=verbose)

    mixed_quant_recipe_factory.__name__ = f"mixed_quant_recipe_{spec.name}"

    object.__setattr__(config_copy, "quant_recipe", mixed_quant_recipe_factory)
    object.__setattr__(config_copy, "mixed_quant_spec_path", spec.source_path)
    object.__setattr__(config_copy, "mixed_quant_spec_name", spec.name)
    return config_copy
