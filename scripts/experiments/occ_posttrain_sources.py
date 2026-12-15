"""Shared LIBERO-Occ helpers from the occ_posttrain_sources experiments."""


def with_metadata_instruction(instruction, mode):
    """A deployment request uses a desired duration category fixed on training data."""
    if mode in (None, "unknown", "plain"):
        return instruction
    if mode not in ("short", "long"):
        raise ValueError(f"Unknown duration condition {mode}")
    return f"{instruction}. Episode duration: {mode}."


def annotate_metadata(sample, draw_full, draw_field):
    """Drop duration metadata independently of the teacher or task outcome."""
    row, *rest = sample
    duration = row.get("duration_bin")
    if draw_full < 0.15 or draw_field < 0.05:
        duration = None
    return ({**row, "instruction": with_metadata_instruction(row["instruction"], duration)}, *rest)
