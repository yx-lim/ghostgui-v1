# Preview And Keyframe Concepts

GhostGUI deliberately separates temporary edits from saved trajectory state.
Understanding that separation prevents accidental exports and makes timeline
behavior predictable.

## State Flow

```text
model home pose
      ↓
committed state at the active time
      ↓ edit target or joint angles
orange preview
      ├─ Preview Path → temporary validation ghosts
      ├─ cancel/time change → discard
      └─ Commit Keyframe → committed keyframe
                                ↓
                         trajectory generation
                                ↓
                         playback and export
```

## Committed State

The model-colored robot represents the pose accepted at the active timeline
time. It is the reference state for edits and the source used by keyframes,
generation, and pose export.

Moving to a time without an existing Keyframe samples the timeline without
inserting an anchor. Navigation, saving, and exporting do not author motion;
Commit Keyframe or an explicit editing operation creates the stored anchor.
Existing Keyframes, including older qpos-only anchors, remain independent.

## Orange Preview

Dragging the transform gizmo, changing a pose value, or changing a joint value
starts an orange preview. The preview is solved in a separate MuJoCo state, so
the committed robot remains fixed while the proposed result changes.

Collision contacts appear as warnings on the preview. Blocking penetration
cannot be committed; shallow advisory contact can be saved with a warning.
Changing the selected time discards an uncommitted preview.

Preview opacity affects only the orange robot. It does not change the Qt window
or scene background opacity.

## Preview Path

**Preview Path** samples the motion that Commit Keyframe would create: from the
previous Keyframe to the orange preview and on to the next Keyframe, 40 samples
per segment. Without neighbouring Keyframes it samples the committed pose to the
preview. It checks finite qpos values, joint limits, and collisions at
intermediate samples. Colliding samples remain visible as red ghosts.

GhostGUI displays the temporary path ghosts even when collision warnings are
present. The command does not change a keyframe, committed state, or export.

## Commit Keyframe

**Commit Keyframe** performs the save operation for the active time:

1. It rejects a non-finite preview or one with blocking penetration.
2. It copies the preview into the committed MuJoCo state.
3. It records the committed qpos state at the active time.
4. It captures the registered logical target frames for trajectory generation.
5. It advances by the configured keyframe interval when possible.

If there is no active preview, the current committed pose is recorded directly.
Committing at an existing time updates that keyframe rather than adding a second
state at the same time.

## Reset And Delete

**Reset** is a one-time action at the active time. It pauses playback, cancels
an active drag, and restores the selected model's home qpos.

**Delete Keyframe** removes both the logical target data and qpos state stored at
the active time when present. It does not delete neighboring keyframes.

## Timeline Retiming

The **Timeline** menu changes Keyframe timestamps without re-solving the robot.
**Insert Time** creates a held interval, **Shift Entire Motion** translates all
Keyframes by one offset, **Move Time Range** relocates a non-overlapping
inclusive range, and **Scale Time Range** changes actual motion speed around a
fixed range start.

Retiming always treats the logical End Effector targets and committed qpos
states as one edit. GhostGUI validates the complete result before replacing
either source, so a range conflict or negative timestamp leaves both unchanged.
Generated motion is derived data and is cleared after a successful retime; run
**Generate** again. The complete replacement is one Undo/Redo action.

Insert Time samples both sources at the insertion boundary and writes the same
pose at the beginning and end of the opened interval. This makes the inserted
time a hold instead of stretching the preceding interpolation. Move Time Range
is a literal Keyframe move: it does not layer, blend, or independently combine
limbs, and a conflicting destination is rejected.

Scale Time Range applies `new time = range start + (old time - range start) /
speed`. Thus `2×` halves a range's duration while `0.5×` doubles it. Slower
scaling is rejected if the expanded range would overlap a later Keyframe.
Optional Export-interval snapping applies to every resulting Keyframe and is
also preflighted for timestamp collapse. Because this changes authoritative
Keyframe times, it affects Generate and all export formats.

### Motion Clips

**Copy Motion Range…** creates a transient, model-specific Motion Clip from an
inclusive range. A clip is a detached snapshot of committed logical target
Keyframes and robot poses, including Joint Angles. When a boundary falls between
Keyframes, GhostGUI samples the committed robot pose and materializes logical
target anchors with forward kinematics when model data is available; otherwise
it uses target interpolation. Exact target Keyframes at the boundary are
preserved. The Orange preview and generated samples are derived or temporary
state and are not copied. Copying changes neither the document nor its history
or dirty state.

**Paste Motion at Current Time** preserves each Keyframe's offset from the
source start. **Paste Motion Reversed at Current Time** instead maps source time
with `destination + (source end - source time)`. Reversal changes only temporal
order; target positions, orientations, and Joint Angles are not mirrored or
negated.

A Paste or Repeat destination may touch existing motion only at a boundary. Any
interior overlap with a copied target track or committed robot-pose range
rejects the complete operation before either source changes, even when no
Keyframe shares the exact time. At an adjacent boundary, an equivalent seam is
represented by one Keyframe and a different seam is rejected. Consequently, a
forward copy can append at the source end only when the source is a closed loop.
A reversed append is naturally continuous: an `A → B` source becomes
`A → B → A`.

**Repeat Motion…** takes an additional-copy count. **Forward** repeats the same
ordering and requires a closed seam between copies. **Ping-pong** alternates
reversed and forward copies. A successful Paste or Repeat expands the timeline
when needed, clears generated motion, and is recorded as one Undo/Redo action.
The Motion Clip remains transient and cannot be pasted into a different robot
model.

## Generation And Playback

Generation samples the logical target tracks created by the keyframes and the
complete qpos states stored by **Commit Keyframe**. A committed qpos is exact at
its Keyframe time. Between Keyframes, manifold-aware qpos interpolation provides
a posture reference while Cartesian End Effector targets remain primary IK
constraints. This preserves redundant elbow and wrist choices without allowing
posture to intentionally reduce End Effector accuracy.

Legacy or target-only trajectories without complete committed timeslices retain
target-only IK behavior. If a logical target conflicts with an exact qpos
anchor, generation stops and asks for the Keyframe to be recommitted.

**Export interval** controls this uniform sampling time step from `0.01 s` to
`10.00 s`. The default `0.01 s` interval is equivalent to 100 Hz. This is
independent of the **Keyframe interval**, which only advances the editing time
after **Commit Keyframe**.

Every exact qpos anchor must lie on the uniform export-time grid. If a Keyframe
time is not divisible from the trajectory start by the selected **Export
interval**, generation stops with an alignment message instead of inserting a
short nonuniform sample.

Playback speed changes wall-clock viewing speed, not the trajectory timestamps.
DSMS motion speed is different: it divides elapsed timestamps during DSMS
export, producing an actual slower or faster downstream reference while leaving
the qpos path unchanged. It does not affect MuJoCo or mjlab exports.
Playback ghosts and Preview Path ghosts are temporary visualizations and are
not exported as additional states.

## Export Rule

Exports use committed or generated states. An orange preview is intentionally
excluded. If a proposed pose should appear in an export, commit its keyframe
first.

**Export source** in Planning defaults to Automatic: use generated motion when
it is current, otherwise use the editable timeline only when no generated motion
is present. Stale generated motion is blocked for playback and export. Run
Generate again, or explicitly choose the editable Keyframe timeline to export
without another IK solve. Pose, target, timing, import, history and AI acceptance
changes invalidate derived motion through its source identity.
