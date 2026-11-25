import dataclasses
from pathlib import Path
import mujoco
from mujoco.studio import messages as mj_messages
import messages as user_messages


def test_so101_asset_compiles():
    xml = Path("assets/robotstudio_so101/so101.xml")
    assert xml.is_file()
    spec = mujoco.MjSpec.from_file(str(xml))
    model = spec.compile()
    assert model.njnt >= 6


def test_message_dataclasses_frozen_and_typed():
    cfg = user_messages.SceneConfigSnapshot(
        seed=3, enable_barrier=True, active_cam="overhead_cam"
    )
    cmd = user_messages.ControllerCommandEvent(action="pick_auto")
    bake = user_messages.BakeEvent()
    tel = user_messages.VisionTelemetrySnapshot(
        fsm_state="IBVS_ALIGN", xy_err_mm=0.45
    )
    assert isinstance(cfg, mj_messages.Snapshot)
    assert isinstance(cmd, mj_messages.Event)
    assert isinstance(bake, mj_messages.Event)
    assert isinstance(tel, mj_messages.Snapshot)
    assert dataclasses.is_dataclass(cfg) and cfg.__dataclass_params__.frozen
