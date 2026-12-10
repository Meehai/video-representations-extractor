# --output_dir_exists_mode=overwrite doesn't work anymore

**Created**: 2025-04-12
**Priority**: 3
**Closed**: n/a

## Description

frames are skipped always due to metadata

also, if I patch it:

```python

        relevant_frames = runtime_args.frames
        if output_dir_exists_mode == "skip_computed":
            relevant_frames = [f for f in runtime_args.frames if f not in repr_metadata.frames_computed()]
            logger.debug(f"Out of {len(runtime_args.frames)} total frames, "
                         f"{len(runtime_args.frames) - len(relevant_frames)} are precomputed and will be skipped.")
```

it fails later

Why: `DataWriter` wipes the format dirs but `.repr_metadata.json` survives, and `RepresentationMetadata` merges its old stats back: every frame is skipped, the run reports 0 computed and leaves the dirs empty.

Strict xfail test (the fix drops the mark): `test/vre/unit/test_vre_output_dir_exists_mode.py::test_vre_run_overwrite_recomputes_every_frame`.
