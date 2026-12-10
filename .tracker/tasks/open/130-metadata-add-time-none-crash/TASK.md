# RepresentationMetadata.add_time(None) crashes on frames with a previous duration

**Created**: 2026-12-09
**Priority**: 2
**Closed**: n/a

**Labels**: bug

## Description

When a batch fails, `do_one_representation` records it with `repr_metadata.add_time(None, batch, ...)`. If those frames
already have a duration from a run with fewer formats, `add_time` adds the old duration to the new one:
`frame_duration += self.run_stats[ix].duration` with `frame_duration = None` -> `TypeError`. So the error handler
throws, `exception_mode` is never honoured and the original exception only shows in the traceback context.

Repro: see 129 (second run).

## Done when

- [ ] a failed batch is recorded as failed (duration None) whatever the frames' previous stats
- [x] strict xfail unit test on `RepresentationMetadata.add_time(None, ...)` over frames that have a duration: `test/vre/unit/test_representation_metadata.py::test_RepresentationMetadata_add_time_none_with_previous_duration`
