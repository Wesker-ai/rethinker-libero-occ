# Rethinker for LIBERO-Occ

When should a robot trust a successful manipulation from a previous scene? Rethinker records the conditions under which an intervention helped, tests those conditions in the current scene, and keeps counterexamples that limit future reuse.

## Memory checks

Use Python 3.11 or later. From the repository root, run the following commands.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The tests use synthetic observations and mocked memory responses. They can run without model weights or a live memory service.
