#!/usr/bin/env python
"""DeepEP's legacy Buffer (V1) and ElasticBuffer (V2) give the same loss and gradients on identical input at EP=2, and so
does ``auto``, which on Hopper takes V1 on ``AUTO_LEGACY_NUM_SMS`` SMs.

Short-sequence guard; long context past the 2³⁰ arena bound is ``test_ep_long_context.py``'s. Single node, since legacy
is intranode-only.
"""

import torch
from transformers import AutoTokenizer

from halo.distributed.expert_parallel.deepep.backends import (
    AUTO_LEGACY_NUM_SMS,
    _ElasticBackend,
    _LegacyBackend,
    deep_ep,
)
from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_SMS
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import current_device, is_hopper_gpu, supports_grouped_mm
from halo.model_loading.parallel.loader import load_distributed_model
from halo.runtime.collectives import barrier
from tests.common.distributed import ensure_model_downloaded
from tests.common.ep_reference import ep_layers, find_router_weight, fixed_chat_batch, full_grad
from tests.common.harness import gpu_test_main
from tests.common.memory import cleanup_memory
from tests.common.models import GPT_OSS_20B
from tests.common.numerics import cos_sim
from tests.common.rank_log import log, log_all

MODEL_NAME = GPT_OSS_20B
EP_SIZE = 2
SEQ_LEN = 256
SEED = 42

LOSS_ABS_TOL = 5e-3  # Same routing + transport: matches to bf16 reduction-order noise.
GRAD_COSINE_MIN = 0.999


def named_grads(model) -> dict[str, tuple[str, torch.Tensor | None]]:
    """Chosen by name before the gradient is read, so a severed one stays None. The caller fails it after the last
    collective: a missing gradient can be rank-specific, and an assert here would leave the peer in the other backend's
    run."""
    expert_name, expert_weight = ep_layers(model)[0].expert_named_params()[0]
    router_name, router_weight = find_router_weight(model)
    return {
        role: (name, None if param.grad is None else full_grad(param).flatten())
        for role, (name, param) in (("expert", (expert_name, expert_weight)), ("router", (router_name, router_weight)))
    }


def _auto_backend() -> type:
    """This test is one 2-GPU job, which ``auto`` runs on V1 on a Hopper GPU with ``AUTO_LEGACY_NUM_SMS`` SMs or more."""
    sms = torch.cuda.get_device_properties(current_device()).multi_processor_count
    return _LegacyBackend if is_hopper_gpu() and sms >= AUTO_LEGACY_NUM_SMS else _ElasticBackend


def run_backend(backend, tokenizer, local_rank):
    device = f"cuda:{local_rank}"
    log(f"\n{'=' * 70}\nBACKEND ep_buffer_backend={backend} (EP={EP_SIZE})\n{'=' * 70}")
    parallelism_config = ParallelismConfig(
        ep_size=EP_SIZE, use_grouped_gemm=supports_grouped_mm(), ep_buffer_backend=backend
    )
    model, _ = load_distributed_model(
        model_name_or_path=MODEL_NAME,
        parallelism_config=parallelism_config,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
        use_liger_kernel=True,
    )
    model.train()
    input_ids, attention_mask, labels = fixed_chat_batch(tokenizer, SEQ_LEN, device, seed=SEED, broadcast=True)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    loss.backward()
    loss_val = loss.item()
    grads = named_grads(model)
    log_all(f"  [{backend}] loss={loss_val:.6f}")

    dispatchers = [
        m.dispatcher for _, m in model.named_modules() if hasattr(m, "dispatcher") and m.dispatcher.backend is not None
    ]
    backends = [d.backend for d in dispatchers]
    want = {"elastic": _ElasticBackend, "legacy": _LegacyBackend, "auto": _auto_backend()}[backend]
    seen = {type(b).__name__ for b in backends}
    backend_ok = seen == {want.__name__}
    log(f"  [{backend}] dispatcher backends in use: {seen} (expected {want.__name__})")

    # Both transports serve every MoE layer from one buffer: V2's arena is ~4 GiB each and V1's ~100 MiB reaches 5.9
    # GiB over 60 layers.
    live = [b for b in backends if b.buffer is not None]
    buffers = {id(b.buffer) for b in live}
    shared_ok = len(live) > 1 and len(buffers) == 1
    log(f"  [{backend}] {len(live)} dispatching layers share {len(buffers)} buffer(s)")

    del model, outputs, loss
    cleanup_memory()
    # DeepEP keeps V1's SM count on its class, so this reads the count the run's V1 buffer was built with.
    v1_num_sms = deep_ep().Buffer.num_sms
    return {
        "loss": loss_val,
        "grads": grads,
        "backend_ok": backend_ok,
        "shared_ok": shared_ok,
        "v1_num_sms": v1_num_sms,
    }


def run(ctx) -> dict:
    ensure_model_downloaded(MODEL_NAME, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    v2 = run_backend("elastic", tokenizer, ctx.local_rank)
    barrier()
    v1 = run_backend("legacy", tokenizer, ctx.local_rank)
    barrier()
    # Last: an auto-chosen V1 pins its SM count on DeepEP's class, which an explicit legacy run after it would inherit.
    auto = run_backend("auto", tokenizer, ctx.local_rank)
    barrier()

    for backend, result in (("elastic", v2), ("legacy", v1), ("auto", auto)):
        for name, grad in result["grads"].values():
            assert grad is not None, f"[{backend}] {name} has no gradient: backward did not reach it"
    expert_name, v1_expert = v1["grads"]["expert"]
    router_name, v1_router = v1["grads"]["router"]
    expert_cos = cos_sim(v1_expert, v2["grads"]["expert"][1], label=expert_name)
    router_cos = cos_sim(v1_router, v2["grads"]["router"][1], label=router_name)
    loss_diff = abs(v1["loss"] - v2["loss"])
    auto_expert_cos = cos_sim(auto["grads"]["expert"][1], v2["grads"]["expert"][1], label=f"auto {expert_name}")
    auto_router_cos = cos_sim(auto["grads"]["router"][1], v2["grads"]["router"][1], label=f"auto {router_name}")
    auto_loss_diff = abs(auto["loss"] - v2["loss"])

    log(f"\n{'=' * 70}\nRESULTS\n{'=' * 70}")
    log(f"  loss:        V2={v2['loss']:.6f}  V1={v1['loss']:.6f}  |Δ|={loss_diff:.2e}")
    log(f"  expert grad cosine: {expert_cos:.6f}  (min {GRAD_COSINE_MIN})")
    log(f"  router grad cosine: {router_cos:.6f}")
    log(f"  auto against V2: |Δloss|={auto_loss_diff:.2e}, expert {auto_expert_cos:.6f}, router {auto_router_cos:.6f}")
    log(
        f"  V1 SM count after the auto run: {auto['v1_num_sms']} (auto on V1 expects {DEEPEP_NUM_SMS or AUTO_LEGACY_NUM_SMS})"
    )

    return {
        "checks": {
            "elastic_selected": v2["backend_ok"],
            "legacy_selected": v1["backend_ok"],
            "elastic_buffer_shared_by_all_layers": v2["shared_ok"],
            "legacy_buffer_shared_by_all_layers": v1["shared_ok"],
            "loss_match": loss_diff <= LOSS_ABS_TOL,
            "expert_grad_match": expert_cos >= GRAD_COSINE_MIN,
            "router_grad_match": router_cos >= GRAD_COSINE_MIN,
            "auto_selected": auto["backend_ok"],
            "auto_loss_match": auto_loss_diff <= LOSS_ABS_TOL,
            "auto_expert_grad_match": auto_expert_cos >= GRAD_COSINE_MIN,
            "auto_router_grad_match": auto_router_cos >= GRAD_COSINE_MIN,
            "auto_v1_on_its_sm_count": _auto_backend() is _ElasticBackend
            or auto["v1_num_sms"] == (DEEPEP_NUM_SMS or AUTO_LEGACY_NUM_SMS),
        }
    }


main = gpu_test_main(min_world_size=2, prefix="ep_buffer_backends")(run)

if __name__ == "__main__":
    main()
