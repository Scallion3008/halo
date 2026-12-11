"""FSDP2 (``fully_shard``) data-parallel gradient sync for every torchrun mode, plus sharding-state helpers. A
multi-layer unit's hooks and :func:`complete_fsdp2_post_backward` drive FSDP2 internals of the installed torch."""

import functools
import logging
import os
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_collectives import AllGatherResult
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    TrainingState,
    _cast_fp_tensor,
    compiled_autograd_enabled,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState, unsafe_setattr_param
from torch.distributed.fsdp._fully_shard._fsdp_param_group import AllGatherState, FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fsdp_state import disable_if_config_true
from torch.distributed.tensor import DTensor
from torch.distributed.utils import _apply_to_tensors
from transformers.modeling_utils import PreTrainedModel

from halo.distributed.mesh import MeshDim, build_dp_mesh, mesh_dim_names
from halo.env import env_flag
from halo.models.introspection.loops import module_calls
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.module_tree import (
    DECODER_LAYER_LIST_ATTRS,
    backbone_with_layers,
    decoder_layers,
    input_embedding_backbone,
    media_module_names,
)
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR, fp32_pinned_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.mtp.head import find_mtp_head
from halo.runtime.collectives import nccl_safe_broadcast
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Decoder layers per FSDP2 shard group under ZeRO-2; a group all-gathers and reduce-scatters once for all of them.
# ZeRO-2 keeps every layer gathered from forward to backward anyway; 6 layers/unit cuts group launch and collective
# overhead 3x over 2-layer units while keeping enough units (e.g. 5 on 30-layer models) to overlap AllGather and
# ReduceScatter without stalling the boundary collectives or bloating staging buffers. Under ZeRO-3 FSDP2 holds the
# running group and its prefetch, so units stay at 1 to preserve the memory bound ZeRO-3 exists for.
LAYERS_PER_UNIT = 6
# Forward kwargs that route into media towers; refused when those towers sit in separate FSDP2 groups.
_MEDIA_INPUT_KEYS = ("pixel_values", "pixel_values_videos", "input_features")
# NCCL before 2.32.6 permutes small NVLS AllGather/ReduceScatter blocks when visible GPUs are out of PCI order
# (NVIDIA/nccl#1906). Groups above this element count (512 KB in bf16) sit well past the tiny-message NVLS path.
_NCCL_NVLS_PCI_FIX_VERSION = (2, 32, 6)
_NVLS_SMALL_GROUP_NUMEL = 262_144


class IdentityParamSet:
    """id()-based membership: FSDP2's ``param not in ignored_params`` falls back to tensor ``__eq__``
    on a hash collision, which raises across shapes (EP's fused 3D experts vs 2D weights)."""

    def __init__(self, params=()):
        self._ids = {id(p) for p in params}

    def __contains__(self, item):
        return id(item) in self._ids

    def __bool__(self):
        return bool(self._ids)


def mixed_precision_policy(
    compute_dtype: torch.dtype, *, fp32_reduce: bool, cast_forward_inputs: bool
) -> MixedPrecisionPolicy:
    """FSDP2 policy computing in ``compute_dtype``, reducing in fp32 under ``fp32_reduce`` (a bf16 sum loses ~10^4x
    precision). ``fully_shard`` requires a non-None policy, so an fp32 run gets a no-op all-fp32 one."""
    return MixedPrecisionPolicy(
        param_dtype=compute_dtype,
        reduce_dtype=torch.float32 if fp32_reduce else compute_dtype,
        cast_forward_inputs=cast_forward_inputs,
    )


def _should_cast_forward_inputs(model: nn.Module) -> bool:
    """False when a layer class declares :data:`FP32_INTERLAYER_RESIDUAL_ATTR`: an fp32 tensor crosses its boundary,
    which one process keeps fp32. A bf16 cast would round it at every boundary, and under non-reentrant GC would save
    bf16 where the recompute keeps fp32, which torch rejects."""
    return not any(getattr(type(module), FP32_INTERLAYER_RESIDUAL_ATTR, False) for module in model.modules())


def _reject_unreachable_decoder_layers(model: nn.Module) -> None:
    """Raise when a generative decoder exposes no decoder-layer list, since the whole model would be one shard group,
    all-gathered for the entire forward. Layer-less shapes this wrap serves (a SentenceTransformer, a classification
    backbone, a PP stage) do not generate."""
    inner = base_transformers_model(model)
    if not (isinstance(inner, PreTrainedModel) and inner.can_generate()):
        return
    raise RuntimeError(
        f"FSDP2 found no decoder-layer list on {type(inner).__name__}: none of "
        f"{DECODER_LAYER_LIST_ATTRS} is reachable from it, so the whole model would be wrapped as one "
        f"shard group and all-gathered for the entire forward instead of per layer. Add this family's "
        f"spelling to DECODER_LAYER_LIST_ATTRS, which every layer-list consumer reads."
    )


def _warn_fp32_pins_cast_by_policy(model: nn.Module, mp_policy: MixedPrecisionPolicy) -> None:
    """Warn when the policy will compute fp32-pinned params in low precision: ``MixedPrecisionPolicy`` casts a whole
    group with no per-parameter dtype, where a single-GPU run keeps fp32."""
    if mp_policy.param_dtype in (None, torch.float32):
        return
    pinned = fp32_pinned_names(model)
    cast_params = [name for name, p in model.named_parameters() if p.dtype == torch.float32 and name in pinned]
    if not cast_params or not is_global_main_process():
        return
    pinned_modules = sorted({name.rsplit(".", 1)[0] for name in cast_params})
    logger.warning(
        f"  FSDP2 mixed precision (param_dtype={mp_policy.param_dtype}) will cast "
        f"{len(cast_params)} fp32-pinned parameter(s) — transformers "
        f"_keep_in_fp32_modules(_strict) on {type(model).__name__} — to {mp_policy.param_dtype} "
        f"for forward/backward compute (storage and optimizer state stay fp32; a single-GPU run "
        f"computes these in fp32). Affected modules: {pinned_modules[:20]}"
        f"{' …' if len(pinned_modules) > 20 else ''}"
    )


def _tied_parameters(model: nn.Module) -> "IdentityParamSet":
    """Parameters reachable under more than one name (``tie_word_embeddings``): ``fully_shard``
    rebinds a shared parameter only within one call, so a tie straddling two calls splits in two."""
    seen: set[int] = set()
    tied = []
    for _name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen:
            tied.append(param)
        seen.add(id(param))
    return IdentityParamSet(tied)


def _uniform_dtype_split(layer: nn.Module, left_out: "IdentityParamSet") -> list[nn.Module]:
    """Submodules of ``layer`` needing their own ``fully_shard`` group, innermost first, so every group's trainable
    params share one dtype (FSDP2 asserts it; an ``fp32_router`` breaks it). The layer keeps the dtype needing fewest
    extra groups; ``left_out`` holds params no group takes. Raises where one module directly owns two dtypes."""

    def trainable(module: nn.Module, *, recurse: bool) -> list[nn.Parameter]:
        return [p for p in module.parameters(recurse=recurse) if p.requires_grad and p not in left_out]

    def own_dtype(module: nn.Module) -> torch.dtype | None:
        dtypes = {p.dtype for p in trainable(module, recurse=False)}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"FSDP2 needs one dtype per shard group, but {type(module).__name__} (in "
                f"{type(layer).__name__}) directly owns trainable parameters of dtypes "
                f"{sorted(map(str, dtypes))}, which no split into submodule groups can separate. Store "
                f"that module's trainable parameters in one dtype."
            )
        return next(iter(dtypes), None)

    def smallest_holder(module: nn.Module) -> nn.Module:
        while not trainable(module, recurse=False):
            holders = [child for child in module.children() if trainable(child, recurse=True)]
            if len(holders) != 1:
                break
            module = holders[0]
        return module

    def split_below(module: nn.Module, group_dtype: torch.dtype) -> list[nn.Module]:
        split = []
        for child in module.children():
            dtypes = {p.dtype for p in trainable(child, recurse=True)}
            if dtypes <= {group_dtype}:
                continue
            if len(dtypes) == 1:
                split.append(smallest_holder(child))
                continue
            own = own_dtype(child)
            if own is not None and own != group_dtype:
                split += [*split_below(child, own), child]
            else:
                split += split_below(child, group_dtype)
        return split

    dtypes = {p.dtype for p in trainable(layer, recurse=True)}
    if len(dtypes) < 2:
        return []
    own = own_dtype(layer)
    candidates = [own] if own is not None else sorted(dtypes, key=str)
    return min((split_below(layer, dtype) for dtype in candidates), key=len)


def _unshard_with_layer(layer: nn.Module, split: list[nn.Module]) -> None:
    """Unshard the ``split`` groups whenever ``layer`` runs forward, since a family can read a submodule's parameters
    without calling it (``F.linear(x, self.gate.weight)``), skipping its own pre-hook. The root post-backward callback
    still reduces their gradients."""

    def _pre_forward(_module: nn.Module, _args: tuple) -> None:
        for module in split:
            module.unshard()

    layer.register_forward_pre_hook(_pre_forward)


def _layer_units(
    layers: Sequence[nn.Module],
    splits: list[list[nn.Module]],
    left_out: list["IdentityParamSet"],
    layers_per_unit: int,
    calls: Sequence[int] | None = None,
) -> list[list[int]]:
    """Indices of consecutive decoder layers, up to ``layers_per_unit`` per unit. A layer whose trainable dtype
    (outside ``splits`` and ``left_out``) differs from its unit's opens the next, since FSDP2 asserts one per group, and
    so does a layer called a different number of times per forward (``calls``, a looped model's loop bound): the unit's
    hooks gather at its first layer and reduce after its last, which a layer called alone between them would skip."""
    units: list[list[int]] = []
    unit_dtypes: set[torch.dtype] = set()
    for index, layer in enumerate(layers):
        in_split = IdentityParamSet(p for module in splits[index] for p in module.parameters())
        dtypes = {
            p.dtype for p in layer.parameters() if p.requires_grad and p not in left_out[index] and p not in in_split
        }
        same_calls = calls is None or not units or calls[units[-1][0]] == calls[index]
        if units and len(units[-1]) < layers_per_unit and len(unit_dtypes | dtypes) <= 1 and same_calls:
            units[-1].append(index)
            unit_dtypes |= dtypes
        else:
            units.append([index])
            unit_dtypes = dtypes
    return units


def layers_per_shard_group(reshard_after_forward: bool) -> int:
    return 1 if reshard_after_forward else LAYERS_PER_UNIT


def _cast_value_if_needed(target_dtype: torch.dtype, value):
    """Equivalent to ``_apply_to_tensors(partial(_cast_fp_tensor, target_dtype), value)`` while returning ``value``
    untouched (zero tuple/dict allocations) when every tensor already matches ``target_dtype`` or is non-floating."""
    t = type(value)
    if t is torch.Tensor:
        if value.dtype is target_dtype or not value.is_floating_point():
            return value
        return value.to(target_dtype)
    if t is tuple:
        changed = False
        out = []
        for item in value:
            new_item = _cast_value_if_needed(target_dtype, item)
            if new_item is not item:
                changed = True
            out.append(new_item)
        return tuple(out) if changed else value
    if t is dict:
        changed = False
        out_dict = None
        for k, v in value.items():
            new_v = _cast_value_if_needed(target_dtype, v)
            if new_v is not v:
                if not changed:
                    out_dict = dict(value)
                    changed = True
                out_dict[k] = new_v
        return out_dict if changed else value
    if t is list:
        changed = False
        out = []
        for item in value:
            new_item = _cast_value_if_needed(target_dtype, item)
            if new_item is not item:
                changed = True
            out.append(new_item)
        return out if changed else value
    if isinstance(value, torch.Tensor):
        return _cast_fp_tensor(target_dtype, value)
    if isinstance(value, (tuple, list, dict)):
        return _apply_to_tensors(functools.partial(_cast_fp_tensor, target_dtype), value)
    return value


def _can_use_fast_all_gather(group: FSDPParamGroup) -> bool:
    """Whether a lazy-initialized ``group`` qualifies for the cached AllGather plan and unified unit storage: uniform
    same-dtype dim-0 FSDP shards on ``world_size > 1`` without custom pre/post all-gather hooks, TP DTensor nesting,
    or CPU offload."""
    if not isinstance(group.mesh_info, FSDPMeshInfo) or not group.fsdp_params:
        return False
    if group._all_gather_process_group.size() <= 1:
        return False
    if getattr(group, "post_forward_mesh_info", None) is not None:
        return False
    if not hasattr(group, "_sharded_state") or not hasattr(group, "_to_unsharded") or not hasattr(group, "_to_sharded"):
        return False
    first_dtype = group.fsdp_params[0]._sharded_param_data.dtype
    for p in group.fsdp_params:
        orig_dtype = getattr(p, "orig_dtype", p._sharded_param_data.dtype)
        param_dtype = getattr(p, "param_dtype", None)
        if orig_dtype is not (param_dtype or orig_dtype):
            return False
        if p.fsdp_placement.dim != 0 or p.is_dtensor:
            return False
        if p._sharded_param_data.dtype is not first_dtype or p._sharded_param_data.device != group.device:
            return False
        inner = p._sharded_local_tensor
        if hasattr(inner, "fsdp_pre_all_gather") or hasattr(inner, "fsdp_post_all_gather"):
            return False
    return True


def _activate_fast_all_gather(group: FSDPParamGroup, orig_unshard) -> bool:
    """Bind the cached AllGather plan and unified 256-byte-aligned ``UntypedStorage`` onto a lazy-initialized
    ``FSDPParamGroup`` (cutting ~10 ms/step CPU across 600 params)."""
    if not _can_use_fast_all_gather(group):
        group.unshard = orig_unshard
        return False

    fsdp_params = group.fsdp_params
    pg = group._all_gather_process_group
    world_size = pg.size()
    rank = pg.rank()
    device = group.device
    device_handle = group.device_handle
    all_gather_inputs = [p._sharded_param_data for p in fsdp_params]
    inp_split_sizes = [t.numel() for t in all_gather_inputs]
    all_gather_input_numel = sum(inp_split_sizes)
    dtype = all_gather_inputs[0].dtype
    elem_size = all_gather_inputs[0].element_size()

    # Pack all unsharded param outputs into one 256-byte-aligned storage so unshard/reshard does 1 resize_ instead of N.
    elem_align = max(1, 256 // elem_size)
    total_elems = 0
    param_elem_offsets: list[int] = []
    for s in inp_split_sizes:
        param_elem_offsets.append(total_elems)
        full_s = world_size * s
        total_elems += ((full_s + elem_align - 1) // elem_align) * elem_align
    total_bytes = total_elems * elem_size
    unit_storage = torch.empty(0, dtype=dtype, device=device).untyped_storage()

    copy_out_views: list[torch.Tensor] = []
    copy_out_views_tuple: tuple[torch.Tensor, ...] = ()
    setattr_unsharded: list[tuple[nn.Module, str, nn.Parameter]] = []
    setattr_sharded: list[tuple[nn.Module, str, nn.Parameter]] = []
    rg_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    plan_initialized = False

    def _init_unit_views() -> None:
        nonlocal copy_out_views_tuple, plan_initialized
        # Lazily bind views once unit_storage is resized to total_bytes on the first unshard, so unused isolated
        # groups (e.g. media towers) allocate zero memory and as_strided sees valid storage bounds.
        with torch.inference_mode(False), torch.no_grad():
            for p, s, elem_off in zip(fsdp_params, inp_split_sizes, param_elem_offsets, strict=True):
                out_1d = torch.empty(0, dtype=dtype, device=device)
                out_1d.set_(unit_storage, elem_off, (world_size * s,), (1,))
                p.all_gather_outputs = [out_1d]
                unsharded_view = torch.as_strided(
                    out_1d,
                    p._orig_size,
                    p._contiguous_orig_stride,
                    storage_offset=elem_off,
                )
                u_param = nn.Parameter(unsharded_view, requires_grad=p.sharded_param.requires_grad)
                p._unsharded_param = u_param
                copy_out_views.append(out_1d.view(world_size, s))
                s_param = p.sharded_param
                rg_pairs.append((s_param, u_param))
                info = p._module_info
                setattr_unsharded.append((info.module, info.param_name, u_param))
                setattr_sharded.append((info.module, info.param_name, s_param))
                for shared_mod, shared_name in zip(info.shared_modules, info.shared_param_names, strict=True):
                    setattr_unsharded.append((shared_mod, shared_name, u_param))
                    setattr_sharded.append((shared_mod, shared_name, s_param))
        copy_out_views_tuple = tuple(copy_out_views)
        plan_initialized = True

    orig_wait_for_unshard = group.wait_for_unshard
    orig_to_unsharded = group._to_unsharded
    orig_to_sharded = group._to_sharded
    _sharded = ShardedState.SHARDED
    _unsharded = ShardedState.UNSHARDED
    _forward = TrainingState.FORWARD
    _pre_backward = TrainingState.PRE_BACKWARD

    def fast_to_unsharded() -> None:
        if not plan_initialized or compiled_autograd_enabled() or torch._dynamo.is_compiling():
            orig_to_unsharded()
            return
        if not group.is_unsharded:
            for s_param, u_param in rg_pairs:
                if u_param.requires_grad is not s_param.requires_grad:
                    u_param.requires_grad_(s_param.requires_grad)
            for mod, attr, u_param in setattr_unsharded:
                unsafe_setattr_param(mod, attr, u_param)
            for p in fsdp_params:
                p.sharded_state = _unsharded
            group._sharded_state = _unsharded

    def fast_to_sharded() -> None:
        if not plan_initialized or compiled_autograd_enabled() or torch._dynamo.is_compiling():
            orig_to_sharded()
            return
        if not group.is_sharded:
            for mod, attr, s_param in setattr_sharded:
                unsafe_setattr_param(mod, attr, s_param)
            if unit_storage.size() != 0:
                unit_storage.resize_(0)
            for p in fsdp_params:
                p.sharded_state = _sharded
            group._sharded_state = _sharded

    def fast_unshard(async_op: bool = False) -> None:
        if group._all_gather_result is not None or group.is_unsharded:
            return
        if not group.unshard_in_backward and group._training_state == _pre_backward:
            return
        if compiled_autograd_enabled() or torch._dynamo.is_compiling() or fsdp_params[0].sharded_state != _sharded:
            orig_unshard(async_op)
            return
        if group._reshard_after_forward_event is not None:
            group._wait_all_gather_streams_on_event(group._reshard_after_forward_event)
            group._reshard_after_forward_event = None
        copy_in_stream, ag_stream = group.comm_ctx.get_all_gather_streams(async_op, group._training_state)
        with torch.no_grad():
            with device_handle.stream(copy_in_stream):
                all_gather_output = group._all_gather_comm.allocate(
                    (all_gather_input_numel * world_size,), dtype=dtype, device=device
                )
                all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
                    all_gather_inputs,
                    all_gather_output,
                    inp_split_sizes,
                    all_gather_input_numel,
                    rank,
                )
            ag_stream.wait_stream(copy_in_stream)
            with device_handle.stream(ag_stream):
                all_gather_work = group._all_gather_comm(
                    output_tensor=all_gather_output,
                    input_tensor=all_gather_input,
                    group=pg,
                    async_op=async_op,
                )
                all_gather_event = ag_stream.record_event()
        group._all_gather_result = AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            (),
            (),
            inp_split_sizes,
        )

    def fast_wait_for_unshard() -> None:
        res = group._all_gather_result
        if res is None:
            return
        if res.param_all_gather_input_dtypes or compiled_autograd_enabled() or torch._dynamo.is_compiling():
            orig_wait_for_unshard()
            return
        async_op = res.all_gather_work is not None
        if group._training_state == _forward and (prev_all_gather_state := group.comm_ctx.all_gather_state):
            group._wait_all_gather_streams_on_event(prev_all_gather_state.event)
            group.comm_ctx.all_gather_state = None
        with torch.no_grad():
            if res.all_gather_event is not None:
                device_handle.current_stream().wait_event(res.all_gather_event)
            if isinstance(res.all_gather_work, dist.distributed_c10d.Work):
                res.all_gather_work.wait()
            if unit_storage.size() != total_bytes:
                unit_storage.resize_(total_bytes)
            if not plan_initialized:
                _init_unit_views()
            ag_2d = res.all_gather_output.view(world_size, -1)
            with torch.autograd._unsafe_preserve_version_counter(copy_out_views_tuple):
                torch.ops.fsdp.split_with_sizes_copy(ag_2d, inp_split_sizes, dim=1, out=copy_out_views)
        fast_to_unsharded()
        copy_out_event = device_handle.Event()
        copy_out_event.record()
        if not async_op and group._training_state == _forward:
            group.comm_ctx.all_gather_state = AllGatherState(res, copy_out_event)
        else:
            group._wait_all_gather_streams_on_event(copy_out_event)
        group._all_gather_result = None

    group._to_unsharded = fast_to_unsharded
    group._to_sharded = fast_to_sharded
    group.unshard = fast_unshard
    group.wait_for_unshard = fast_wait_for_unshard
    group._halo_fast_all_gather_installed = True
    return True


def _install_fast_all_gather(group: FSDPParamGroup) -> None:
    """Arm one-shot activation of the fast AllGather path on ``group``'s first ``unshard()`` (after FSDP2's
    ``lazy_init`` has populated ``orig_dtype``/``param_dtype`` and without touching unused isolated groups)."""
    if getattr(group, "_halo_fast_all_gather_armed", False):
        return
    if not isinstance(group.mesh_info, FSDPMeshInfo) or not group.fsdp_params:
        return
    if group._all_gather_process_group.size() <= 1:
        return
    orig_unshard = group.unshard

    def lazy_arm_unshard(async_op: bool = False) -> None:
        if _activate_fast_all_gather(group, orig_unshard):
            group.unshard(async_op)
        else:
            orig_unshard(async_op)

    group.unshard = lazy_arm_unshard
    group._halo_fast_all_gather_armed = True


def _install_unit_hooks(unit: list[nn.Module]) -> None:
    """Replace torch's forward hooks on a multi-layer ``fully_shard`` group so its layers train as in groups of their
    own, per-layer GC included. The first layer's pre-forward and the last's post-forward bracket the forward, and each
    later layer casts its inputs as its own group would. transformers checkpoints a layer's ``forward``, inside these
    hooks; a decoder loop checkpointing the layer's ``__call__`` (Bailing/Ling remote code) runs them in the recompute.
    There torch would start the group at whichever module runs first, in a reentrant recompute its last layer, whose
    post-backward would reduce and reshard the group before the layers below ran backward. So the first layer's
    recompute registers the backward hooks a reentrant forward under ``no_grad`` could not, and each later layer
    re-gathers what a reshard after forward freed."""
    state = unit[0]._get_fsdp_state()
    group = state._fsdp_param_group
    if group is None:
        return
    # One handle covers torch's pre- and post-forward hooks on every module of the group.
    state._pre_forward_hook_handle.remove()
    first, last = unit[0], unit[-1]
    policy = state._mp_policy
    cast_dtype = policy.param_dtype if policy.cast_forward_inputs and policy.param_dtype else None

    @disable_if_config_true
    def first_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        args, kwargs = state._pre_forward(module, args, kwargs)
        if is_bw() and group._training_state == TrainingState.PRE_BACKWARD:
            # PRE_BACKWARD here means a reentrant checkpoint around this layer alone, whose forward registered nothing.
            # A non-reentrant recompute builds a graph that never runs backward, so the hook is inert there.
            args, kwargs = group._register_post_backward_hook(args, kwargs)
        return args, kwargs

    @disable_if_config_true
    def first_post_forward(module: nn.Module, args: tuple, output):
        return state._post_forward(module, args, output) if is_bw() else output

    @disable_if_config_true
    def later_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # FSDP2's pre-forward casts unless the group is in PRE_BACKWARD, as in a non-reentrant recompute.
        if cast_dtype is not None and state._training_state != TrainingState.PRE_BACKWARD:
            args = _cast_value_if_needed(cast_dtype, args)
            kwargs = _cast_value_if_needed(cast_dtype, kwargs)
        if is_bw() and not group.is_unsharded:
            group.unshard()
            group.wait_for_unshard()
        return args, kwargs

    @disable_if_config_true
    def last_post_forward(module: nn.Module, args: tuple, output):
        return output if is_bw() else state._post_forward(module, args, output)

    first.register_forward_pre_hook(first_pre_forward, prepend=True, with_kwargs=True)
    first.register_forward_hook(first_post_forward)
    for layer in unit[1:]:
        layer.register_forward_pre_hook(later_pre_forward, prepend=True, with_kwargs=True)
    last.register_forward_hook(last_post_forward)


def _reject_media_inputs(_module: nn.Module, _args: tuple, kwargs: dict) -> None:
    """Refuse media kwargs on a model whose media modules were isolated into separate FSDP2 groups."""
    present = [key for key in _MEDIA_INPUT_KEYS if kwargs.get(key) is not None]
    if not present:
        return
    raise ValueError(
        f"Received media input(s) {present} on a model whose media towers were isolated into separate FSDP2 "
        f"groups (separate_media_groups=True) for text-only training: a rank receiving media while peers do not "
        f"would deadlock on the isolated tower's AllGather/ReduceScatter. Run with separate_media_groups=False "
        f"(a multimodal dataset path) when training on media rows."
    )


def _install_media_input_refusal(model: nn.Module) -> None:
    """Idempotently guard ``model`` against media inputs when its media towers live in separate FSDP2 groups."""
    if _reject_media_inputs in model._forward_pre_hooks.values():
        return
    model.register_forward_pre_hook(_reject_media_inputs, with_kwargs=True)


def _group_holds_any_param(module: nn.Module, param_ids: set[int]) -> bool:
    """Whether ``module``'s FSDP2 parameter group owns at least one parameter whose id is in ``param_ids``."""
    group = module._get_fsdp_state()._fsdp_param_group if isinstance(module, FSDPModule) else None
    return group is not None and any(id(fsdp_param.sharded_param) in param_ids for fsdp_param in group.fsdp_params)


def _agree_unsharded_grad_presence(group: FSDPParamGroup) -> None:
    """COLLECTIVE over the group's reduce: a rank whose batch holds no image reaches no tower parameter, so its
    reduce-scatter would take a smaller list than its peers' and fault or hang. Zero-filled where another rank holds a
    gradient; what no rank reached keeps ``grad is None``, so a text-only run never writes its tower."""
    trainable = [fsdp_param for fsdp_param in group.fsdp_params if fsdp_param.sharded_param.requires_grad]
    if not trainable:
        return
    local = [
        fsdp_param.unsharded_param.grad is not None or fsdp_param.unsharded_accumulated_grad is not None
        for fsdp_param in trainable
    ]
    is_cuda = group.device.type == "cuda"
    present = torch.tensor(local, dtype=torch.uint8, pin_memory=is_cuda).to(group.device, non_blocking=is_cuda)
    # MAX along the shard dim, then along the replicate dim, is the MAX over every rank of an HSDP mesh.
    if isinstance(group.mesh_info, FSDPMeshInfo):
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
    if isinstance(group.mesh_info, DDPMeshInfo):
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
    # Every rank joins the all_reduce above, but a rank already holding every grad needs no DtoH readback.
    if not all(local):
        for fsdp_param, here, anywhere in zip(trainable, local, present.tolist(), strict=True):
            if anywhere and not here:
                fsdp_param.unsharded_param.grad = torch.zeros_like(fsdp_param.unsharded_param)
    # The reduce takes one dtype, and an earlier microstep moved its parameters' gradients to the reduce dtype.
    if any(fsdp_param.unsharded_accumulated_grad is not None for fsdp_param in trainable):
        for fsdp_param in trainable:
            fsdp_param.accumulate_unsharded_grad_if_needed()
            fsdp_param.to_accumulated_grad_if_needed()


def _has_out_of_order_cuda_pci_devices() -> bool:
    """Whether visible CUDA devices are not in ascending physical PCI bus order."""
    if not torch.cuda.is_available():
        return False
    count = torch.cuda.device_count()
    if count <= 1:
        return False
    pci_ids: list[tuple[int, int, int]] = []
    try:
        for index in range(count):
            props = torch.cuda.get_device_properties(index)
            pci_ids.append((props.pci_domain_id, props.pci_bus_id, props.pci_device_id))
    except AttributeError:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        parts = [part.strip() for part in visible.split(",") if part.strip()]
        if len(parts) > 1 and all(part.isdigit() for part in parts):
            indices = [int(part) for part in parts]
            return indices != sorted(indices)
        return False
    return pci_ids != sorted(pci_ids)


def _nccl_nvls_reorders_small_groups() -> bool:
    """Whether NCCL may hit NVIDIA/nccl#1906 on tiny NVLS AllGather/ReduceScatter groups."""
    if not torch.cuda.is_available():
        return False
    if os.environ.get("NCCL_NVLS_ENABLE") == "0":
        return False
    nccl_version = torch.cuda.nccl.version()
    if nccl_version >= _NCCL_NVLS_PCI_FIX_VERSION:
        return False
    return _has_out_of_order_cuda_pci_devices()


def _install_layer_unit_prefetch(trunk_unit_heads: Sequence[nn.Module], *, reshard_after_forward: bool) -> bool:
    """Wire 1-unit explicit forward prefetch (and backward prefetch under ZeRO-3) across consecutive decoder units."""
    if not env_flag("HALO_FSDP_PREFETCH", True) or len(trunk_unit_heads) <= 1:
        return False
    if not all(isinstance(head, FSDPModule) for head in trunk_unit_heads):
        return False
    for index in range(len(trunk_unit_heads) - 1):
        trunk_unit_heads[index].set_modules_to_forward_prefetch([trunk_unit_heads[index + 1]])
        if reshard_after_forward:
            trunk_unit_heads[index + 1].set_modules_to_backward_prefetch([trunk_unit_heads[index]])
    return True


def _agree_grad_presence_before_reducing(module: nn.Module) -> None:
    """On a composite's embedding and root groups, the ones holding what only an image row reaches."""
    group = module._get_fsdp_state()._fsdp_param_group if isinstance(module, FSDPModule) else None
    if group is None:
        return
    post_backward = group.post_backward

    def agreeing_post_backward(*unused) -> None:
        # Both flags are rank-uniform, so every rank enters together: a backward leaves a group resharded or, held
        # gathered, still gathered everywhere, and an accumulating one reduces nothing yet.
        if group.reduce_grads and group.is_unsharded:
            _agree_unsharded_grad_presence(group)
        post_backward(*unused)

    group.post_backward = agreeing_post_backward


def apply_fsdp2_per_layer(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    reshard_after_forward: bool,
    ignored_params: "IdentityParamSet",
    *,
    layers_per_unit: int | None = None,
    separate_media_groups: bool = False,
) -> int:
    """Apply FSDP2 per unit of consecutive decoder layers, then to the backbone and the root; returns the group count.
    A layer mixing trainable dtypes first gets nested groups. An MTP head is a unit of its own on either placement: it
    runs past every trunk layer from the backbone's forward hook, and in a shared group a reshard frees the weights its
    backward reads before the gradient reaches the hidden state that would re-gather them. With
    ``separate_media_groups=True``, each media tower sits in its own shard group before the backbone so text-only runs
    never all-gather or reduce-scatter it."""
    _warn_fp32_pins_cast_by_policy(model, mp_policy)
    underlying_model = backbone_with_layers(model) or model

    # Shard the module whose forward consumes ``embed_tokens``: a group on a nested backbone unshards
    # it after the composite parent above has already embedded the ids.
    embed_backbone = input_embedding_backbone(model) or underlying_model

    # A tied weight spans two `_shard` calls; reserve it for the root call or fully_shard silently
    # severs the tie, leaving each half with half the gradient.
    root_reserved = _tied_parameters(model) if model is not embed_backbone else IdentityParamSet()

    def _left_out(modules: tuple[nn.Module, ...], reserved: "IdentityParamSet") -> "IdentityParamSet":
        return IdentityParamSet(
            p for module in modules for p in module.parameters() if p in ignored_params or p in reserved
        )

    def _shard(*modules: nn.Module, reserved: "IdentityParamSet") -> None:
        scoped = _left_out(modules, reserved)
        fully_shard(
            modules[0] if len(modules) == 1 else list(modules),
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
            **({"ignored_params": scoped} if scoped else {}),
        )

    layers = decoder_layers(underlying_model)
    if layers is None:
        _reject_unreachable_decoder_layers(model)

    sharded = 0
    split_off: list[str] = []
    media_names = media_module_names(model)
    fold_embed_backbone = False
    backbone_remaining: list[nn.Parameter] = []
    if separate_media_groups and media_names:
        candidate_media: list[tuple[str, nn.Module]] = []
        for name in media_names:
            media_mod = model.get_submodule(name)
            if media_mod is model or media_mod is embed_backbone:
                continue
            media_left_out = _left_out((media_mod,), root_reserved)
            if not any(param not in media_left_out for param in media_mod.parameters()):
                continue
            candidate_media.append((name, media_mod))

        if candidate_media:
            layer_param_ids = (
                {id(param) for layer in layers for param in layer.parameters()} if layers is not None else set()
            )
            media_param_ids = {id(param) for _name, media_mod in candidate_media for param in media_mod.parameters()}
            backbone_remaining = [
                param
                for param in embed_backbone.parameters()
                if param not in ignored_params
                and param not in root_reserved
                and id(param) not in layer_param_ids
                and id(param) not in media_param_ids
            ]
            backbone_remaining_ids = {id(param) for param in backbone_remaining}
            root_only = [
                param
                for param in model.parameters()
                if param not in ignored_params
                and id(param) not in backbone_remaining_ids
                and (param in root_reserved or (id(param) not in layer_param_ids and id(param) not in media_param_ids))
            ]
            backbone_trainable_dtypes = {param.dtype for param in backbone_remaining if param.requires_grad}
            root_trainable_dtypes = {param.dtype for param in root_only if param.requires_grad}
            # When tied embeddings live in root_reserved and media towers are isolated, embed_backbone often holds only
            # 1D final norm weight(s); bundling them into root eliminates a tiny shard group (and NVIDIA/nccl#1906).
            fold_embed_backbone = (
                model is not embed_backbone
                and layers is not None
                and all(param.ndim < 2 for param in backbone_remaining)
                and len(backbone_trainable_dtypes | root_trainable_dtypes) <= 1
            )
            backbone_numel = sum(param.numel() for param in backbone_remaining)
            if (
                not fold_embed_backbone
                and 0 < backbone_numel < _NVLS_SMALL_GROUP_NUMEL
                and _nccl_nvls_reorders_small_groups()
            ):
                if is_global_main_process():
                    logger.warning(
                        f"    - Disabling separate_media_groups: visible CUDA devices are out of PCI order on "
                        f"NCCL < {'.'.join(map(str, _NCCL_NVLS_PCI_FIX_VERSION))} with NVLS enabled (NVIDIA/nccl#1906) "
                        f"and isolating media would leave a {backbone_numel}-element backbone group."
                    )
                candidate_media = []

        isolated_media: list[str] = []
        for name, media_mod in candidate_media:
            media_left_out = _left_out((media_mod,), root_reserved)
            media_splits = _uniform_dtype_split(media_mod, media_left_out)
            for sub in media_splits:
                _shard(sub, reserved=root_reserved)
            _shard(media_mod, reserved=root_reserved)
            if media_splits:
                _unshard_with_layer(media_mod, media_splits)
            sharded += 1 + len(media_splits)
            isolated_media.append(name)
        if isolated_media:
            _install_media_input_refusal(model)
            if is_global_main_process():
                logger.info(
                    f"    - Isolated {len(isolated_media)} unused media module(s) into separate FSDP2 group(s): "
                    f"{isolated_media}"
                )

    if layers is not None:
        head = find_mtp_head(model)
        trunk = [layer for layer in layers if layer is not head]
        layers = trunk if head is None else [*trunk, head]
        left_out = [_left_out((layer,), root_reserved) for layer in layers]
        splits = [_uniform_dtype_split(layer, scoped) for layer, scoped in zip(layers, left_out, strict=True)]
        per_unit = layers_per_shard_group(reshard_after_forward) if layers_per_unit is None else layers_per_unit
        layer_calls = module_calls(model)
        units = _layer_units(trunk, splits, left_out, per_unit, [layer_calls.get(id(layer), 1) for layer in trunk])
        trunk_unit_count = len(units)
        if head is not None:
            units.append([len(trunk)])
        trunk_unit_heads: list[nn.Module] = []
        for unit_index, unit in enumerate(units):
            unit_layers = [layers[index] for index in unit]
            for index in unit:
                split_off += [type(module).__name__ for module in splits[index]]
                for module in splits[index]:
                    _shard(module, reserved=root_reserved)
            _shard(*unit_layers, reserved=root_reserved)
            if len(unit_layers) > 1:
                _install_unit_hooks(unit_layers)
            for index in unit:
                if splits[index]:
                    _unshard_with_layer(layers[index], splits[index])
            if unit_index < trunk_unit_count:
                trunk_unit_heads.append(unit_layers[0])
            sharded += 1 + sum(len(splits[index]) for index in unit)
        if all(layer_calls.get(id(layer), 1) == 1 for layer in trunk):
            _install_layer_unit_prefetch(trunk_unit_heads, reshard_after_forward=reshard_after_forward)
        if not fold_embed_backbone:
            _shard(embed_backbone, reserved=root_reserved)
            sharded += 1
        elif is_global_main_process():
            logger.info(
                f"    - Bundled {len(backbone_remaining)} 1D backbone parameter(s) into the root FSDP2 group "
                f"(avoiding a small standalone backbone shard group)"
            )
        if split_off and is_global_main_process():
            logger.info(
                f"    - {len(split_off)} submodule(s) sharded as their own group for a uniform trainable "
                f"dtype per group: {sorted(set(split_off))}"
            )

    # With no reachable layer list the root is sharded anyway, or nothing would sync its gradients.
    if model is not embed_backbone or layers is None:
        _shard(model, reserved=IdentityParamSet())
        sharded += 1

    if config_declares_multimodality(getattr(model, "config", None)) and media_names:
        media_trainable_ids = {
            id(param)
            for name in media_names
            for param in model.get_submodule(name).parameters()
            if param.requires_grad
        }
        if media_trainable_ids:
            for module in {embed_backbone, model}:
                if _group_holds_any_param(module, media_trainable_ids):
                    _agree_grad_presence_before_reducing(module)
    for group in fsdp2_param_groups(model):
        _install_fast_all_gather(group)
    return sharded


def _apply_fsdp2(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    topology: str,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
    separate_media_groups: bool = False,
) -> None:
    mp_policy = mixed_precision_policy(
        compute_dtype,
        fp32_reduce=fp32_reduce,
        cast_forward_inputs=_should_cast_forward_inputs(model),
    )
    label = "FULL_SHARD" if reshard_after_forward else "SHARD_GRAD_OP"

    if is_global_main_process():
        logger.info(f"  Applying FSDP2 for data parallelism ({label}, {topology}):")
        logger.info(f"    - DP group size: {dp_mesh.size()}")
        logger.info(f"    - Mixed precision: {mp_policy.param_dtype}")
        logger.info(f"    - reshard_after_forward: {reshard_after_forward}")
        logger.info(f"    - Decoder layers per shard group: {layers_per_shard_group(reshard_after_forward)}")
        if not mp_policy.cast_forward_inputs:
            logger.info("    - cast_forward_inputs: False (model maintains an fp32 inter-layer residual)")
        if ignored_params:
            logger.info(f"    - Ignored params: {len(ignored_params)} (EP-module params and frozen dtype exclusions)")

    sharded = apply_fsdp2_per_layer(
        model,
        dp_mesh,
        mp_policy,
        reshard_after_forward,
        IdentityParamSet(ignored_params or ()),
        separate_media_groups=separate_media_groups,
    )

    if is_global_main_process():
        logger.info(f"  ✓ FSDP2 ({label}) applied for data parallelism ({sharded} shard groups)")


def _require_single_device_params(model: nn.Module) -> None:
    """Raise unless every param is on one device. The check is rank-local and the mesh construction after it
    collective, so one rank skipping instead would hang the others."""
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(
            f"FSDP2 requires single-device modules, but this rank's model has parameters on "
            f"{sorted(str(d) for d in devices)}. This comes from device_map='auto'/offload; use "
            f"device_map=None under torchrun and let FSDP place the shards."
        )


def _broadcast_from_first_coordinate(tensor: torch.Tensor, mesh: DeviceMesh, dims: list[int]) -> None:
    """COLLECTIVE over ``mesh``'s groups along ``dims``, in order: ``tensor`` takes each group's first copy."""
    wire = tensor if tensor.is_contiguous() else tensor.contiguous()
    for dim in dims:
        group = mesh.get_group(dim)
        nccl_safe_broadcast(wire, src=dist.get_global_rank(group, 0), group=group)
    if wire is not tensor:
        tensor.copy_(wire)


def _start_replicas_identical(model: nn.Module, dp_mesh: DeviceMesh, replicated: IdentityParamSet) -> int:
    """COLLECTIVE over ``dp_mesh``: every parameter more than one DP rank holds a copy of takes the first copy; returns
    how many this rank broadcast. FSDP2, unlike DDP, broadcasts no module state and those copies only average
    gradients, so a tensor drawn per rank (a LoRA adapter, a new head row) stays different all run."""
    broadcast = 0
    with torch.no_grad():
        for param in model.parameters():
            data = param.data
            if isinstance(data, DTensor) and data.device_mesh == dp_mesh:
                tensor = to_local(data)
                dims = [dim for dim, placement in enumerate(data.placements) if placement.is_replicate()]
            elif param in replicated:
                tensor, dims = data, list(range(dp_mesh.ndim))
            else:
                continue
            # A group shares its shard index, so an empty shard (dim 0 narrower than the shard group) is empty on each.
            if dims and tensor.numel():
                _broadcast_from_first_coordinate(tensor, dp_mesh, dims)
                broadcast += 1
    return broadcast


def apply_fsdp2_for_dp(
    model: nn.Module,
    dp_size: int,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    ignored_params: list[nn.Parameter] | None = None,
    dp_group: dist.ProcessGroup | None = None,
    reshard_after_forward: bool = False,
    dp_replicate_size: int = 1,
    ignored_params_replicated: bool = False,
    separate_media_groups: bool = False,
) -> bool:
    """Wrap ``model`` per unit of decoder layers for data-parallel grad sync in place; returns whether it ran.
    ``ignored_params`` (EP modules, frozen params of a dtype no trainable one shares) stay out;
    ``ignored_params_replicated`` declares each a whole copy on every DP rank. ``dp_replicate_size > 1`` shards within
    a domain, replicates across (HSDP)."""
    if dp_size <= 1:
        if is_global_main_process():
            logger.info("  Single GPU — skipping FSDP2")
        return False

    _require_single_device_params(model)

    dp_mesh = build_dp_mesh(dp_size, dp_replicate_size=dp_replicate_size, dp_group=dp_group)
    _apply_fsdp2(
        model,
        dp_mesh,
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=(
            f"HSDP {dp_replicate_size}×{dp_size // dp_replicate_size} (replicate×shard)"
            if dp_replicate_size > 1
            else "1D full-shard"
        ),
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
        separate_media_groups=separate_media_groups,
    )
    replicated = IdentityParamSet((ignored_params or ()) if ignored_params_replicated else ())
    broadcast = _start_replicas_identical(model, dp_mesh, replicated)
    if broadcast and is_global_main_process():
        logger.info(f"  ✓ {broadcast} replicated parameters start from their first copy")
    return True


def apply_fsdp2_for_tp(
    model: nn.Module,
    device_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    dp_size: int,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
    separate_media_groups: bool = False,
) -> bool:
    """Wrap the DP dimension of a TP run over ``device_mesh``, the one its params are sharded on; returns whether it
    ran. ``dp_size`` is the caller's ``data_parallel_size``, never ``world // tp_size``. ``ignored_params`` are EP
    modules, which sync themselves."""
    if dp_size <= 1:
        logger.info("  DP=1 under TP: no FSDP2 wrap (DTensor and EP sync carry the gradients)")
        return False

    _require_single_device_params(model)

    if MeshDim.DP not in mesh_dim_names(device_mesh):
        raise RuntimeError(
            f"TP+DP (dp_size={dp_size}) requires a device mesh with a {MeshDim.DP!r} dimension, but the "
            f"model's mesh has {mesh_dim_names(device_mesh)}. Rebuild the mesh via "
            f"build_dp_tp_mesh — training without DP grad sync silently diverges."
        )

    _apply_fsdp2(
        model,
        device_mesh[MeshDim.DP],
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=f"DP×TP {dp_size}×{device_mesh[MeshDim.TP].size()}",
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
        separate_media_groups=separate_media_groups,
    )
    return True


def fsdp2_modules(model: nn.Module) -> list[FSDPModule]:
    """Every ``fully_shard``-wrapped module under ``model``, as a list so the per-window toggle can cache it."""
    return [module for module in model.modules() if isinstance(module, FSDPModule)]


def reshard_fsdp2_modules(model: nn.Module) -> None:
    """Re-register every FSDP2 module's sharded DTensor params before a state-dict API call (per-rank). An eval forward
    leaves the transient unsharded params registered: ``get_optimizer_state_dict`` maps params by identity
    (``KeyError: 0``) and ``set_model_state_dict`` would write into buffers the next unshard discards."""
    for module in fsdp2_modules(model):
        module.reshard()


def fsdp2_param_groups(model: nn.Module) -> list[FSDPParamGroup]:
    """Each ``fully_shard`` module's parameter group, once each (a multi-layer unit's layers share one)."""
    groups = (module._get_fsdp_state()._fsdp_param_group for module in fsdp2_modules(model))
    return list({id(group): group for group in groups if group is not None}.values())


def _holds_unsharded_grad(group: FSDPParamGroup) -> bool:
    """Whether a parameter of ``group`` holds a gradient FSDP2 has not reduce-scattered onto its shard: autograd's
    on the unsharded parameter, or the accumulator a ``set_requires_gradient_sync(False)`` microstep keeps."""
    for fsdp_param in group.fsdp_params:
        unsharded = getattr(fsdp_param, "_unsharded_param", None)
        if unsharded is not None and (unsharded.grad is not None or fsdp_param.unsharded_accumulated_grad is not None):
            return True
    return False


def complete_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> int:
    """COLLECTIVE where a group reduces: run FSDP2's post-backward on every group a finished backward left gathered or
    holding an unsharded gradient, then make the current stream wait on the reductions; returns how many
    reduce-scattered. Which groups reduce follows rank-local gradient state, so every rank must run each layer equally
    often per backward. A one-module group whose hooks run inside a reentrant checkpoint (a nested group inside a
    checkpointed layer, or a module whose call the checkpoint wraps) and which runs K>1 times in one backward gets
    FSDP2's post-backward hook in only one recompute. The others find it PRE_BACKWARD, re-gather it and accumulate into
    the unsharded gradient, and the root's final callback skips it as POST_BACKWARD: K-1 contributions never reach the
    sharded gradient, and the gathered params outlive the optimizer step. transformers' ``GradientCheckpointingLayer``
    checkpoints ``forward``, inside its own group's hooks, so each of its forwards is hooked. A multi-layer unit's group
    is finished by the callback's later visit. Since ``post_backward`` is idempotent and honours the window flags, this
    is a no-op wherever every forward was hooked."""
    pending = [group for group in groups if group.is_unsharded or _holds_unsharded_grad(group)]
    busy = [
        f"{group!r}: {group._training_state.name}" for group in pending if group._training_state != TrainingState.IDLE
    ]
    if busy:
        raise RuntimeError(
            f"complete_fsdp2_post_backward ran while FSDP2 groups were mid-pass ({busy[:4]}): it finishes a "
            f"backward whose root final callback has already run, never one in flight."
        )
    reducing = [group for group in pending if group.reduce_grads and _holds_unsharded_grad(group)]
    for group in pending:
        with group.use_training_state(TrainingState.IDLE):
            group.post_backward()
    # The root final callback's tail: each group's reduce and HSDP all-reduce, then the last reduce-scatter,
    # whose input buffer stays referenced until the stream has consumed it.
    for group in pending:
        group.finalize_backward()
    for comm_ctx in {id(group.comm_ctx): group.comm_ctx for group in pending}.values():
        reduce_scatter = comm_ctx.reduce_scatter_state
        if reduce_scatter is None:
            continue
        if reduce_scatter.event is not None:
            comm_ctx.device_handle.current_stream().wait_event(reduce_scatter.event)
        comm_ctx.reduce_scatter_state = None
    return len(reducing)


def reject_unfinished_fsdp2_backward(groups: list[FSDPParamGroup]) -> None:
    """Raise if a group's post-backward is undone after :func:`complete_fsdp2_post_backward`: an unreduced gradient is
    missing from what the clip and optimizer read, and a group left gathered feeds the next forward params the step
    never reached. Rank-local, so a leftover on some ranks raises there while peers wait in the next collective."""
    unreduced = [repr(group) for group in groups if group.reduce_grads and _holds_unsharded_grad(group)]
    gathered = [repr(group) for group in groups if group.reshard_after_backward and group.is_unsharded]
    if not unreduced and not gathered:
        return
    raise RuntimeError(
        f"FSDP2 post-backward left undone after complete_fsdp2_post_backward: {len(unreduced)} group(s) still "
        f"hold an unreduced gradient {unreduced[:4]} and {len(gathered)} armed to reshard are still gathered "
        f"{gathered[:4]}. Training on would step sharded gradients missing those contributions. Either a "
        f"backward ran outside the trainer's training_step, or the FSDP2 internals the completion drives "
        f"(FSDPParamGroup.post_backward and the unsharded gradients it reduces) changed in torch "
        f"{torch.__version__}."
    )
