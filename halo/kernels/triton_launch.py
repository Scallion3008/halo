"""A Triton kernel launched without Triton's per-launch Python once Triton itself has launched it at the same
specialization. ``JITFunction.run`` rebuilds its options, hashes a cache key, checks the kernel's globals and builds
launch metadata on every call: about 11 us of host time for a small kernel, of which the launch proper is about 4."""

from __future__ import annotations

from triton import knobs
from triton.runtime import driver
from triton.runtime.jit import JITFunction

# On each kernel: (device, specialization, options) -> the CompiledKernel Triton's own launch picked for them. Kept on
# the kernel, not in a dict keyed by it, as a JITFunction hashes through a locked property.
_COMPILED_ATTR = "_halo_launch_compiled"


def launch(kernel: JITFunction, grid: tuple[int, ...], *args, **kwargs) -> None:
    """``kernel[grid](*args, **kwargs)``. Triton's own binder specializes the arguments, so a launch reuses the compiled
    kernel Triton picked for exactly that device, specialization and options, launched on the current stream as Triton
    launches it; anything else, a first launch included, goes through Triton. So does every launch while a hook
    watches launches (a profiler's) or pipeline stages. The one check skipped is Triton's per-launch guard that the
    kernel's globals still hold the values it was compiled with, which needs a global reassigned mid-run to fire."""
    runtime = knobs.runtime
    if (
        not isinstance(kernel, JITFunction)
        or kernel.pre_run_hooks
        or runtime.launch_enter_hook.calls
        or runtime.launch_exit_hook.calls
        or runtime.add_stages_inspection_hook is not None
    ):
        kernel[grid](*args, **kwargs)
        return
    active = driver.active
    device = active.get_current_device()
    # The two options JITFunction.run adds before it binds.
    options = dict(kwargs)
    options["debug"] = options.get("debug", kernel.debug) or runtime.debug
    options["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    bound_args, specialization, bound_options = kernel.device_caches[device][4](*args, **options)
    key = (device, tuple(specialization), str(bound_options))
    compiled_by_key = kernel.__dict__.get(_COMPILED_ATTR)
    if compiled_by_key is None:
        compiled_by_key = kernel.__dict__[_COMPILED_ATTR] = {}
    compiled = compiled_by_key.get(key)
    if compiled is None:
        compiled_by_key[key] = kernel[grid](*args, **kwargs)
        return
    grid_0 = grid[0]
    grid_1 = grid[1] if len(grid) > 1 else 1
    grid_2 = grid[2] if len(grid) > 2 else 1
    # No launch metadata and no hooks: with both hook chains empty, Triton's launch calls them to no effect.
    compiled.run(
        grid_0,
        grid_1,
        grid_2,
        active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,
        None,
        None,
        *bound_args.values(),
    )
