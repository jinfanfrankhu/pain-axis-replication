"""Runtime shims that let the authors' 4.3 scripts load model families they did not run.

Nothing here changes what the scripts compute; it only makes loading, templating and
training work on newer architectures. Applied with compat.apply() before the
authors' module is executed.

- AutoModelForCausalLM.from_pretrained falls back to AutoModelForImageTextToText
  for vision-language checkpoints (Qwen3.8 = model_type qwen3_5).
- NO_THINKING=1: the chat template is rendered with enable_thinking=False (Qwen3.8),
  so every family answers without a reasoning block, as the pre-registration fixes.
- Gemma-3's conditional-generation forward asks for token_type_ids when labels are
  given (training). Text-only rows get zeros, which is what the processor would give.
- A bare DynamicCache() gets the loaded model's config when that model has linear-attention
  layers (Qwen3.8), so the authors' incremental decoding builds the right cache layer types.
- cuDNN attention is disabled (fails on H200 with torch 2.11).
"""
import os

_LOADED = {}


def apply():
    import torch
    import transformers

    torch.backends.cuda.enable_cudnn_sdp(False)

    auto = transformers.AutoModelForCausalLM
    if not getattr(auto, "_compat_patched", False):
        orig = auto.from_pretrained.__func__ if hasattr(auto.from_pretrained, "__func__") else auto.from_pretrained

        def from_pretrained(cls, repo, *a, **k):
            try:
                model = orig(cls, repo, *a, **k)
            except (ValueError, KeyError) as e:
                print(f"[compat] AutoModelForCausalLM failed for {repo} ({str(e)[:120]}); "
                      f"loading AutoModelForImageTextToText", flush=True)
                model = transformers.AutoModelForImageTextToText.from_pretrained(repo, *a, **k)
            _LOADED["config"] = model.config
            return model
        auto.from_pretrained = classmethod(from_pretrained)
        auto._compat_patched = True

    # Hybrid models (Qwen3.8: linear + full attention) need a cache built from the config;
    # the authors' script calls DynamicCache() bare, which builds attention-only layers.
    dc = transformers.DynamicCache
    if not getattr(dc, "_compat_patched", False):
        orig_init = dc.__init__

        def dc_init(self, ddp_cache_data=None, config=None, *a, **k):
            if config is None and ddp_cache_data is None and _LOADED.get("config") is not None:
                text_cfg = _LOADED["config"].get_text_config(decoder=True)
                if any("linear" in str(t) for t in (getattr(text_cfg, "layer_types", None) or [])):
                    config = _LOADED["config"]
            orig_init(self, ddp_cache_data, config, *a, **k)
        dc.__init__ = dc_init
        dc._compat_patched = True

    if os.environ.get("NO_THINKING") == "1":
        orig_tok = transformers.AutoTokenizer.from_pretrained

        def tok_no_thinking(*a, **k):
            tok = orig_tok(*a, **k)
            apply_tpl = tok.apply_chat_template

            def patched(conversation, *aa, **kk):
                kk.setdefault("enable_thinking", False)
                return apply_tpl(conversation, *aa, **kk)
            tok.apply_chat_template = patched
            return tok
        transformers.AutoTokenizer.from_pretrained = tok_no_thinking

    try:
        from transformers.models.gemma3 import modeling_gemma3 as g3
        cls = g3.Gemma3ForConditionalGeneration
        if not getattr(cls, "_compat_patched", False):
            orig_fwd = cls.forward
            import functools

            @functools.wraps(orig_fwd)   # generate() inspects forward's signature
            def forward(self, *a, input_ids=None, token_type_ids=None, labels=None, **k):
                if labels is not None and token_type_ids is None and input_ids is not None:
                    token_type_ids = torch.zeros_like(input_ids)
                return orig_fwd(self, *a, input_ids=input_ids, token_type_ids=token_type_ids, labels=labels, **k)
            cls.forward = forward
            cls._compat_patched = True
    except Exception as e:  # older transformers without gemma3
        print(f"[compat] gemma3 shim skipped: {e}")
