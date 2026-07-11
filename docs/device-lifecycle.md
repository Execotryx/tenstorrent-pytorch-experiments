# Device lifecycle and hang containment

## The invariant

Every hardware-owning process must have one obvious lifecycle:

```text
open → execute → synchronize → close
```

The close path belongs in `finally`. Add `atexit` and SIGINT/SIGTERM handling for interactive work, but remember that neither runs after `SIGKILL`, a hard process crash, or some firmware/driver hangs.

## Why probing became a problem

The four-device cluster exposed repeated open/probe hangs for device IDs 0–3. A subprocess probe with a timeout initially seemed safer, but it introduced a second device-opening actor and could leave the parent without a trustworthy view of device state.

The progression was:

- direct open;
- isolated probe per device;
- probe stderr capture;
- retries and watchdog;
- watchdog deferred until after a successful open;
- probe disabled when it was not producing reliable progress;
- explicit `--device-id` preferred over scanning every device.

## Recommended process isolation

For a multi-phase pipeline, let one subprocess own the device for one phase. Use:

- `shell=False`;
- `stdin=subprocess.DEVNULL`;
- `start_new_session=True`;
- one log per phase;
- explicit `TT_DEVICE_ID` propagation;
- a bounded timeout;
- process-group termination on timeout.

This cannot repair a wedged driver, but it prevents the orchestration process from accumulating half-open Python state.

## Operational checklist

1. Run `tt-smi` before Python.
2. Select a device explicitly with `TT_DEVICE_ID` or a CLI flag.
3. Do not open a device at module import time.
4. Start watchdog timing after open unless the goal is specifically to bound open itself.
5. Synchronize before close when the API exposes synchronization.
6. Close in `finally`, including `KeyboardInterrupt`.
7. After a firmware-level hang, inspect/reset with the supported TT-SMI procedure rather than repeatedly spawning probes.

## What the historical runs established

After reboot, device 0 did open and progressed into the Adam arithmetic error. That proved at least one failure was above the hardware-open layer. Keep hardware, compiler, runtime-memory, and Python-operation failures as separate hypotheses; do not treat every stalled run as the same problem.
