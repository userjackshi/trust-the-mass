from __future__ import annotations

import pytest
import torch

from kvbench.engine.metering import (
    DerivedTiming,
    MeteringError,
    RawTimingEvents,
    TorchPeakMemoryMeter,
    derive_timing,
)


class FixtureTimingRule:
    identifier = "test-only-timing-v1"

    def derive(self, events: RawTimingEvents) -> DerivedTiming:
        return DerivedTiming(
            rule_id=self.identifier,
            time_to_first_token_seconds=(events.first_token_ready_ns - events.started_ns) / 1e9,
            tokens_per_second=events.generated_token_count
            / ((events.completed_ns - events.first_token_ready_ns) / 1e9),
        )


def _events() -> RawTimingEvents:
    return RawTimingEvents(
        started_ns=1_000_000_000,
        prefill_model_completed_ns=1_100_000_000,
        first_eviction_completed_ns=1_200_000_000,
        first_token_ready_ns=1_250_000_000,
        completed_ns=2_250_000_000,
        generated_token_count=4,
    )


def test_named_timing_rule_derives_metrics_from_raw_events() -> None:
    derived = derive_timing(_events(), FixtureTimingRule())
    assert derived.rule_id == "test-only-timing-v1"
    assert derived.time_to_first_token_seconds == pytest.approx(0.25)
    assert derived.tokens_per_second == pytest.approx(4.0)


def test_sabotage_nonmonotonic_raw_events_are_rejected() -> None:
    with pytest.raises(MeteringError, match="monotonic"):
        RawTimingEvents(
            started_ns=10,
            prefill_model_completed_ns=20,
            first_eviction_completed_ns=19,
            first_token_ready_ns=30,
            completed_ns=40,
            generated_token_count=1,
        )


def test_sabotage_negative_derived_metric_is_rejected() -> None:
    class BrokenRule:
        identifier = "test-only-broken-v1"

        def derive(self, events: RawTimingEvents) -> DerivedTiming:
            del events
            return DerivedTiming(
                rule_id=self.identifier,
                time_to_first_token_seconds=-1.0,
                tokens_per_second=1.0,
            )

    with pytest.raises(MeteringError, match="nonnegative"):
        derive_timing(_events(), BrokenRule())


def test_cpu_peak_meter_marks_gpu_measurement_unavailable_not_zero() -> None:
    meter = TorchPeakMemoryMeter()
    meter.start(torch.device("cpu"))
    observation = meter.finish()
    assert observation.device_type == "cpu"
    assert observation.peak_gpu_memory_available is False
    assert observation.peak_gpu_memory_bytes is None

