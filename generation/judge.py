import os
import sys

os.environ.setdefault("NLTK_DATA", "/mnt/faster1/hvb40/nltk_data")

import transformers

JUDGE_MODEL_NAME = "flan-t5-large"
JUDGE_DEVICE = os.environ.get("JUDGE_DEVICE", "cuda:5")  # pinned to an idle GPU (checked via nvidia-smi)
# Moved a few times as other users' jobs claimed earlier GPUs. Also: the eval harness and the
# live app are separate processes, so pinning both to the same GPU doesn't share one loaded
# model - each loads its own copy, which can fill the GPU if run at the same time.
JUDGE_CACHE_DIR = "/mnt/faster1/hvb40/hf_cache/minicheck_ckpts"  # keep model weights off home quota

_judge = None  # lazy-loaded once, reused across calls


def _load_judge():
    # MiniCheck's Inferencer hardcodes device_map="auto", which isn't safe to trust unpinned on
    # a shared GPU server. A post-hoc .to(device) breaks accelerate's internal hooks, so the
    # device is forced at load time instead via a scoped patch on this one call.
    from minicheck.minicheck import MiniCheck

    original_from_pretrained = transformers.AutoModelForSeq2SeqLM.from_pretrained

    def _pinned_from_pretrained(*args, **kwargs):
        kwargs["device_map"] = {"": JUDGE_DEVICE}
        return original_from_pretrained(*args, **kwargs)

    transformers.AutoModelForSeq2SeqLM.from_pretrained = _pinned_from_pretrained
    try:
        return MiniCheck(model_name=JUDGE_MODEL_NAME, cache_dir=JUDGE_CACHE_DIR)
    finally:
        transformers.AutoModelForSeq2SeqLM.from_pretrained = original_from_pretrained


def get_judge():
    global _judge
    if _judge is None:
        _judge = _load_judge()
    return _judge


def score_claims(claims: list[str], context_text: str) -> list[float]:
    # Independent NLI-style entailment check (MiniCheck-FT5) - not the model that generated the
    # answer, to avoid self-grading bias. Returns one support probability (0-1) per claim.
    if not claims:
        return []
    judge = get_judge()
    docs = [context_text] * len(claims)
    _, raw_prob, _, _ = judge.score(docs=docs, claims=claims)
    return raw_prob


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print('Usage: python faithfulness_judge.py "<context text>" "<claim text>"')
        sys.exit(1)

    scores = score_claims([sys.argv[2]], sys.argv[1])
    print(f"support probability: {scores[0]:.4f}")
