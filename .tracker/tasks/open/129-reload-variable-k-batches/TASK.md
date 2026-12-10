# Reload from disk fails for variable-K outputs (SIFT, SuperPoint) at batch_size > 1

**Created**: 2026-12-09
**Priority**: 2
**Closed**: n/a

**Labels**: bug

## Description

`VRE._load_from_disk_if_possible` stacks a batch's npz files with `np.array([rep.load_from_disk(x) ...])`. A descriptor
representation stores `(K, D)` per frame and K varies per frame, so a batch of 2+ frames raises
`ValueError: ... inhomogeneous shape`. `compute()` avoids this by returning an object array (one `(K, D)` per frame).

Repro: SIFT with `batch_size: 2`, run once with `image_format: not-set` (npz only), then again with `png` and
`--output_dir_exists_mode skip_computed`: the second run reloads the npz batch and fails. With batch_size 1 it works.
The failure is then hidden by 130.

## Done when

- [ ] reloading a batch of variable-K outputs gives the same object array `compute()` gives
- [x] strict xfail test, on the reload path (a full re-run hits 130 first): `test/vre/unit/test_vre_load_from_disk.py::test_vre_load_from_disk_variable_k_batch`
- [ ] test: SIFT (or a fake variable-K representation) run twice as above, batch_size 2
