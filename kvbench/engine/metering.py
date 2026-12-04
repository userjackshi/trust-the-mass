"""Raw timing and device-memory observations with injected derivation rules."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Protocol

import torch


class MeteringError(ValueError):
    """Raised when raw observations or derived meter values are invalid."""


class Clock(Protocol):
    """Monotonic nanosecond clock used by generation."""

    def now_ns(self) -> int:
        """Return one monotonic observation."""
        ...


class PerfCounterClock:
    """Production monotonic clock implementation."""

    def now_ns(self) -> int:
        return time.perf_counter_ns()


@dataclass(frozen=True)
class RawTimingEvents:
    """Uninterpreted event boundaries for one generated answer."""

    started_ns: int
    prefill_model_completed_ns: int
    first_eviction_completed_ns: int
    first_token_ready_ns: int
    completed_ns: int
    generated_token_count: int

    def __post_init__(self) -> None:
        values = (
            self.started_ns,
            self.prefill_model_completed_ns,
            self.first_eviction_completed_ns,
            self.first_token_ready_ns,
            self.completed_ns,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise MeteringError("timing observations must be nonnegative integer nanoseconds")
        if tuple(sorted(values)) != values:
            raise MeteringError("timing observations must be monotonic")
        if (
            isinstance(self.generated_token_count, bool)
            or not isinstance(self.generated_token_count, int)
            or self.generated_token_count < 1
        ):
            raise MeteringError("generated_token_count must be a positive integer")

    def to_record(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class DerivedTiming:
    """Named interpretation of raw timing events."""

    rule_id: str
    time_to_first_token_seconds: float
    tokens_per_second: float

    def __post_init__(self) -> None:
        if not self.rule_id or self.rule_id != self.rule_id.strip():
            raise MeteringError("timing rule identifier is invalid")
        for name, value in (
            ("time_to_first_token_seconds", self.time_to_first_token_seconds),
            ("tokens_per_second", self.tokens_per_second),
        ):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise MeteringError(f"{name} must be finite and nonnegative")

    def to_record(self) -> dict[str, float | str]:
        return asdict(self)


class TimingRule(Protocol):
    """Required named rule for deriving reported timing values."""

    identifier: str

    def derive(self, events: RawTimingEvents) -> DerivedTiming:
        """Interpret raw event boundaries."""
        ...


def derive_timing(events: RawTimingEvents, rule: TimingRule) -> DerivedTiming:
    """Apply and validate one explicitly named timing rule."""
    identifier = getattr(rule, "identifier", None)
    if not isinstance(identifier, str) or not identifier or identifier != identifier.strip():
        raise MeteringError("timing rule must expose a nonempty identifier")
    derived = rule.derive(events)
    if not isinstance(derived, DerivedTiming):
        raise MeteringError("timing rule must return DerivedTiming")
    if derived.rule_id != identifier:
        raise MeteringError("derived timing rule identifier disagrees with the supplied rule")
    return derived


@dataclass(frozen=True)
class DeviceMemoryObservation:
    """Raw peak-memory availability and value for the model device."""

    device_type: str
    peak_gpu_memory_available: bool
    peak_gpu_memory_bytes: int | None

    def __post_init__(self) -> None:
        if not self.device_type or self.device_type != self.device_type.strip():
            raise MeteringError("device_type is invalid")
        if self.peak_gpu_memory_available:
            if (
                isinstance(self.peak_gpu_memory_bytes, bool)
                or not isinstance(self.peak_gpu_memory_bytes, int)
                or self.peak_gpu_memory_bytes < 0
            ):
                raise MeteringError("available GPU peak memory must be nonnegative bytes")
        elif self.peak_gpu_memory_bytes is not None:
            raise MeteringError("unavailable GPU peak memory must be null, not a numeric fallback")

    def to_record(self) -> dict[str, bool | int | str | None]:
        return asdict(self)


class PeakMemoryMeter(Protocol):
    """Device-aware raw peak-memory observation seam."""

    def start(self, device: torch.device) -> None:
        """Start one measurement window."""
        ...

    def finish(self) -> DeviceMemoryObservation:
        """Finish the window and return the raw observation."""
        ...


class TorchPeakMemoryMeter:
    """Read the pinned tensor runtime's allocator peak when the model is on a GPU."""

    def __init__(self) -> None:
        self._device: torch.device | None = None

    def start(self, device: torch.device) -> None:
        if self._device is not None:
            raise MeteringError("peak-memory meter was already started")
        self._device = torch.device(device)
        if self._device.type == "cuda":
            if not torch.cuda.is_available():
                raise MeteringError("model requested a GPU but the tensor runtime reports none")
            torch.cuda.synchronize(self._device)
            torch.cuda.reset_peak_memory_stats(self._device)

    def finish(self) -> DeviceMemoryObservation:
        if self._device is None:
            raise MeteringError("peak-memory meter was not started")
        device = self._device
        self._device = None
        if device.type != "cuda":
            return DeviceMemoryObservation(
                device_type=device.type,
                peak_gpu_memory_available=False,
                peak_gpu_memory_bytes=None,
            )
        torch.cuda.synchronize(device)
        return DeviceMemoryObservation(
            device_type=device.type,
            peak_gpu_memory_available=True,
            peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated(device)),
        )

