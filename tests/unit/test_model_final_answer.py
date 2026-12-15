import pytest
from experience_memory.model_final_answer import final_answer_text


def test_native_final_answer_only_no_reasoning_fallback():
    assert (
        final_answer_text('reason text {"wrong":0}<answer>{"route":"stop"}</answer>')
        == '{"route":"stop"}'
    )
    assert final_answer_text('<answer>```json\n{"ok":true}\n```</answer>') == '{"ok":true}'
    assert final_answer_text('{"ok":true}') == '{"ok":true}'
    with pytest.raises(ValueError):
        final_answer_text('<answer>{"ok":true}')
    with pytest.raises(ValueError):
        final_answer_text("<answer>{}</answer><answer>{}</answer>")
