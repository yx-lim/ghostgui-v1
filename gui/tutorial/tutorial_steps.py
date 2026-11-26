"""Tutorial step definitions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TutorialStep:
    id: str
    title: str
    body: str
    target: str | tuple[str, ...] | None = None
    before_show: str | None = None
    position_card_near_target: bool = True
    card_placement: str = "auto"


FIRST_MOTION_TUTORIAL = [
    TutorialStep(
        id="welcome",
        title="First Motion Walkthrough",
        body=(
            "This guided tour follows the main GhostGUI workflow: select a "
            "frame, move it into an orange preview, commit a keyframe, generate a "
            "trajectory, and export the result."
        ),
        before_show="show_3d_view",
    ),
    TutorialStep(
        id="choose_model",
        title="Choose A Robot",
        body=(
            "The robot model controls the available joints, frames, geometry, "
            "and home pose. Open the Robot menu to choose the active model."
        ),
        target="robotMenu",
        before_show="expand_setup",
        card_placement="below",
    ),
    TutorialStep(
        id="select_frame",
        title="Select A Target Frame",
        body=(
            "Choose the body, site, or logical frame you want to edit. For a "
            "first motion, a hand target such as left_hand is usually easiest "
            "to see. You can also double-click the robot to choose the target "
            "to edit."
        ),
        target="targetFrameCombo",
        before_show="expand_target_pose",
    ),
    TutorialStep(
        id="move_target",
        title="Move The Target",
        body=(
            "Drag the 3D transform gizmo or adjust the pose controls. The "
            "orange robot shows the temporary IK preview before it is saved. "
            "Press T for translate, R for rotate, or E/Esc to cancel a drag."
        ),
        target=(
            "moveToolButton",
            "rotateToolButton",
            "gizmoVisibilityButton",
        ),
        before_show="expand_end_effector_editor",
    ),
    TutorialStep(
        id="preview_path",
        title="Preview Path Checks Motion",
        body=(
            "Preview Path validates the motion from the previous Keyframe "
            "through the orange preview to the next Keyframe. It does not "
            "save the pose by itself."
        ),
        target="planPreviewButton",
        before_show="show_3d_view",
    ),
    TutorialStep(
        id="slice_pose",
        title="Commit Keyframe Saves The Pose",
        body=(
            "Commit Keyframe records the preview at the active time and advances "
            "the timeline by the keyframe interval."
        ),
        target="sliceButton",
        before_show="show_3d_view",
    ),
    TutorialStep(
        id="repeat_motion",
        title="Optionally Repeat The Motion",
        body=(
            "For periodic motion, use Timeline > Copy Motion Range…, then "
            "Paste Motion at Current Time, Paste Motion Reversed at Current "
            "Time, or Repeat Motion…. A reversed paste changes time order only "
            "and can extend A → B into A → B → A."
        ),
        target="timelineMenu",
        before_show="expand_setup",
        card_placement="below",
    ),
    TutorialStep(
        id="generate",
        title="Generate The Trajectory",
        body=(
            "After you have saved one or more keyframes, Generate samples the "
            "timeline into a robot trajectory for playback and export. Choose "
            "Export interval in Planning to set its time step."
        ),
        target="quickGenerateButton",
        before_show="show_3d_view",
    ),
    TutorialStep(
        id="export",
        title="Export The Result",
        body=(
            "Use File > Export > Trajectory to choose MuJoCo, DSMS, or mjlab. "
            "Export source in Planning chooses fresh generated motion or the editable "
            "Keyframe timeline; stale generated motion requires Generate again or "
            "an explicit editable source choice. "
            "File > Import > Trajectory accepts the same three formats; DSMS "
            "uses its reference folder, while mjlab asks for its source sample "
            "interval. "
            "Set DSMS motion speed in Planning when DSMS time.csv should carry "
            "a genuinely slower or faster reference. Unsaved orange previews "
            "are not exported."
        ),
        target="fileMenu",
        before_show="expand_setup",
        card_placement="below",
    ),
]
