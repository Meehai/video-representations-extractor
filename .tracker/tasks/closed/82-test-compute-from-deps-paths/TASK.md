# Unit test: compute_from_dependencies_paths

**Created**: 2024-11-17
**Priority**: 1
**Closed**: 2026-12-10

**Labels**: bug

## Description

we don't have any unit test for this... it failed in colab lol.

The colab failure was a missing comma in the assert (`assert isinstance(...) (self, ...)` -> `TypeError: 'bool' object is not callable`), fixed in 13ecc26. Test (passes): `test/vre/unit/representations/test_task_mapper.py::test_TaskMapper_compute_from_dependencies_paths` (one dep as a Path, several as a list, a dep whose disk format differs from its memory format, a TaskMapper over a TaskMapper). Leftover: the `TODO(!82)` in `vre/representations/task_mapper.py` can go.
