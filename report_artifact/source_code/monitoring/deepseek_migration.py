"""DeepSeek request compatibility and explicitly counterfactual cost estimates."""
from copy import deepcopy

PRICE_DATE = "2026-11-30"
PRICE_SOURCE = "https://api-docs.deepseek.com/quick_start/pricing/"
RATES = {
    "deepseek-flash": {"input": .30, "cached_input": .006, "cache_write": .30, "output": 1.20},
    "deepseek-v4-pro": {"input": 1.32, "cached_input": .044, "cache_write": 1.32, "output": 3.96},
}


def compatible_request(original, model):
    if model not in RATES:
        raise ValueError("Use the currently verified DeepSeek model IDs")
    if original.get("previous_response_id") or original.get("conversation"):
        raise ValueError("DeepSeek is stateless; reconstruct full local history before migrating an agent")
    if original.get("background"):
        raise ValueError("DeepSeek does not support this background request")
    converted = deepcopy(original)
    converted["model"] = model
    for key in ("store", "service_tier", "prompt_cache_key", "prompt_cache_retention", "metadata", "background"):
        converted.pop(key, None)
    if "extra_body" in converted:
        extra = converted["extra_body"]
        if set(extra) - {"prompt_cache_options"}:
            raise ValueError("Unreviewed provider-specific extra_body parameters")
        converted.pop("extra_body")
    return converted


def reprice_same_tokens(usage, model):
    """No cache-write surcharge; ranges reflect DeepSeek peak/off-peak rates.

    This deliberately holds token counts and cache hits fixed. It is not a
    forecast of tokenization, output length, quality, or actual cache behavior.
    """
    inp, cached, output = (usage[key] for key in ("input_tokens", "cached_input_tokens", "output_tokens"))
    if not 0 <= cached <= inp or output < 0:
        raise ValueError("Invalid token counts")
    rates = RATES[model]
    peak = ((inp-cached)*rates["input"] + cached*rates["cached_input"] + output*rates["output"])/1e6
    return {"off_peak_usd": peak / 2, "peak_usd": peak, "counterfactual_same_tokens_and_cache": True}
