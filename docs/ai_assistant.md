# Motion Assistant

The right-sidebar **Motion Assistant** creates and edits motion from ordinary
language. AI support is optional; standard GhostGUI editing works without an AI
package or API key.

## Configure A Provider

Open **Settings**, choose Gemini or Anthropic, and select a compatible model.
Keys can be stored in the operating-system credential store, kept only for the
current process, or supplied through `GOOGLE_API_KEY`, `GEMINI_API_KEY`, or
`ANTHROPIC_API_KEY`. GhostGUI never saves a key in a project or plain UI
preferences. **Test Connection** makes a small read-only provider request and
caches a successful result for that provider, model, and key identity during
the current process.

The pinned optional AI baseline is:

- `google-genai==2.21.0` with `gemini-3.7-flash`;
- `anthropic==1.4.0` with `claude-opus-5-5` (Claude Sonnet 5.5 and Haiku 5.5
  are also listed; any served model ID can be typed in Settings);
- `keyring==25.7.0` for secure credential storage.

## Create Or Edit Motion

1. Optionally select a Keyframe, End Effector, Joint Angle, or time range.
2. Describe the result naturally, such as “Move the entire robot 5 cm higher,”
   “keep both hands planted,” or “create a 5-second burpee.”
3. Press Enter or use the send button. Use Shift+Enter for a new line.
4. Follow the activity in the conversation while GhostGUI plans and validates
   the update. The valid staged result appears automatically as an **Orange
   preview** that can be scrubbed or played.
5. Choose **Refine preview** before sending a follow-up that should build on the
   staged result. A normal new message replaces the unaccepted candidate from
   the last accepted motion. Choose **Accept** or **Discard** on the result card
   when review is complete.

The compact activity list follows the newest work automatically. Its small
left-hand status indicators distinguish the active step from completed steps.
**Generate** is not required before reviewing, refining, or accepting an AI
motion; the Orange preview samples the staged editable motion directly.

GhostGUI automatically supplies a bounded description of the active robot and
motion. It includes named Joint Angles, root pose, End Effector forward
kinematics, pelvis and torso state, current time, the selected interval, and
up to 8 representative numerical samples by default with complete ordered qpos
states; consecutive duplicate poses are collapsed. It
does not send the dense motion timeline by default. For vision-capable models, normal
Each generation or refinement also captures up to eight rendered views automatically.
Each image carries an explicit motion time in both its metadata and a visible
timestamp overlay. The user does not need to take screenshots or calculate
coordinates.

If frame capture is unavailable, numerical context is still used and the
candidate shows a warning. A text-only provider can use the same workflow
without images.

## How Motion Is Produced

The provider returns a compact motion specification, not CSV or dense qpos.
GhostGUI performs all numerical work locally using its existing robot model,
timeline interpolation, FK, IK, Joint Angle editing, retiming, and constraint
machinery. Supported intent includes:

- exact root offsets over a time range, with sampled boundary Keyframes when
  the interval contains no already-authored Keyframe;
- holding a sampled whole-body, Joint Angle, or joint-group pose;
- retiming an interval;
- exact local repetition of an existing interval, including optional
  alternating forward/reversed copies;
- explicit named Joint Angle and joint-group targets;
- End Effector targets and locks through IK;
- pelvis, torso, and other logical-frame targets through IK; and
- sparse semantic Keyframes for new motion, interpolated locally to a normal
  dense qpos trajectory;
- sparse complete qpos Keyframes for coordinated or contact-rich whole-body
  motion, interpolated locally without IK; and
- model-owned whole-body primitives when the active robot advertises one.

The Unitree G1 advertises a local `burpee` primitive. Claude selects the intent
and duration, but does not invent the Joint Angles for this known motion.
GhostGUI builds a no-jump burpee through standing, crouch, hands-plant
transition, registered front-down prone push-up, return transition, crouch, and
standing phases. It uses the bundled `g1-pushup.csv` pose as the authoritative
prone reference and reports the no-jump limitation in the proposal. If a
provider nevertheless returns free-form whole-body qpos for a recognized
burpee request or front-down burpee refinement, a narrow local policy replaces
it with this registered primitive before execution.

For repeat, duplicate, loop, or append-copy requests, the provider selects the
source interval and number of additional copies but does not reproduce any
Joint Angle values. GhostGUI captures that interval from the staged local
motion and appends exact complete copies through the same Motion Clip planner
used by **Repeat Motion…**. This preserves all logical and qpos Keyframes,
checks model compatibility and boundary seams, and enforces the 120-second
timeline limit before changing the Orange preview.

For qpos-native generation, every provider anchor must match the active model's
complete qpos width. **Replace** creates a new motion. **Patch** preserves the
existing motion outside its interval and keeps the original qpos at both patch
boundaries. GhostGUI uses MuJoCo position-manifold interpolation so floating-root
quaternions are not linearly blended, then derives the editable logical
Keyframes from final qpos through FK. Qpos is authoritative for this operation.

The default workflow makes one provider planning request. If the returned
structure is malformed, GhostGUI may make exactly one repair request containing
the original instruction, parser error, and expected compact contract. An IK or
execution failure does not start an autonomous repair loop. No path accepts raw
dense qpos generation, arbitrary code, shell commands, DSMS, RL, hardware, or
robot-control operations.

Spatial holds of a hand, foot, or ankle use `lock_end_effector`; anatomical
ankle wording is resolved to the model's registered foot End Effector. The
`hold_pose` operation is reserved for whole-body, Joint Angle, and joint-group
values. When a request combines a body movement with a planted-hand or
planted-foot constraint, the movement operation carries those locked End
Effectors with it. GhostGUI applies the body target and restores each locked
pose inside one atomic local operation, then verifies every hold against the
same 1 mm position and 0.01 rad orientation tolerances used by final FK
validation.

The older semantic ToolRegistry/PlanExecutor workflow remains available in the
codebase for compatibility and developer use, but it is not the normal Motion
Assistant path.

## Working Copy And Review

AI work happens in a detached document-level working copy. Orange is only its
presentation. **Accept** atomically replaces the committed motion and creates
one history entry, so Undo restores the exact previous motion. **Discard** drops
the complete candidate. A normal message sent while a candidate is staged marks
that candidate **Superseded** and starts from the last accepted motion. Choosing
**Refine preview** first instead starts from the current staged candidate. Each
successful refinement compares Orange against an immutable snapshot of the
previous candidate, so the newest change remains visible. The visible
conversation remains available, while provider context retains only the active
goal and a bounded number of intentional refinements.

Each provider/local-execution request is transactional. Operation, validation,
provider, and cancellation failures restore its pre-request checkpoint. An
invalid candidate is therefore never used as the input to the next request.
Accept and Discard clear the candidate sampler and Orange render state before
the next editing workflow. Playback-cache or renderer cleanup failures are
reported without allowing one failed cleanup step to skip the others.

After Accept or Discard, the completed conversation remains visible until the
next user message. Opening, creating, or restoring a different motion starts a
fresh transcript so messages cannot be mistaken for context belonging to the
new document.

Motion-mutating controls are currently disabled while the UI owns an unresolved
AI session. The session and motion-service boundaries already support manual
edits on the working copy: those edits are recorded as human-authored, invalidate
validation, and take priority over later AI refinement. This direct-manipulation
UI can therefore be enabled later without redesigning the AI layer.

Existing motion is conservatively seeded as human-authored. Metadata and
protection persist with projects, and unknown content fails closed. Baseline
human motion may change only when the requested operation explicitly scopes it;
protected content and human corrections made during the current session remain
immutable to later AI operations. All identity lookup stays behind the metadata
service so timestamp-based MVP identity can be migrated to stable Keyframe IDs.
Replacement-style operations submit only actual before/after entity changes to
the provenance gate. Recomputing FK for an unchanged protected foot therefore
does not falsely count as editing that foot. If an edit really would move
protected or in-session human content, the inline failure identifies the block
reason and the affected Keyframe name and time.

## Validation And Warnings

After local execution, GhostGUI validates the exact current candidate revision.
Malformed trajectories, invalid time data or qpos width, NaN/Inf, invalid
floating-root quaternions, out-of-range Joint Angles, inconsistent FK targets,
impossible execution, and protection
violations prevent **Accept**. Collision observations are authoring warnings and
remain available under **Warnings and details** on the result card; they do not claim dynamics, balance, actuator,
contact-stability, or hardware feasibility. Any later candidate mutation
invalidates validation until that exact revision passes again.

Model-owned burpee generation adds stricter local gates before staging: exact
standing endpoints, the registered front-down prone pose, hand/foot support
proximity, bounded root and Joint Angle continuity, and no blocking collision
at any generated sample. These checks are specific to the primitive and do not
turn generic motion validation into a dynamics or hardware safety proof.

## Failures, Limits, And Diagnostics

Missing credentials, authentication errors, provider rate limits, timeouts,
network failures, malformed responses, and cancellation leave committed motion
unchanged. These events appear inline without erasing earlier messages, with
long technical diagnostics collapsed behind **Details**. Requests are bounded by instruction/context size, 8 images at a
512-pixel maximum dimension, 8,192 motion-planning output tokens, 16 operations,
16 sparse Keyframes, and a 180-second default timeout. A timeout diagnostic
records the bounded model, output-token limit, text size, image count, and image
bytes without recording secrets. An explicit provider
`max_tokens` stop may retry once at the hard 16,384-token ceiling. Other AI
features retain their 4,096-token default. Gemini uses one outbound SDK request
by default and does not automatically retry quota errors. Generated motion is
capped at the editor's 120-second timeline limit.

Developer diagnostics are disabled by default. Setting `GHOSTGUI_AI_DEBUG=1`
records bounded, secret-scrubbed JSON in `.ghostgui-ai-debug/`, which is
gitignored. It records prompts, selected timestamps and frame hashes, normalized
responses, parsed specifications, execution and validation results, usage, and
latency. Workflow failures record the sanitized error type, provider stop reason,
usage, and returned content-block types when available—never API keys,
authorization headers, keyring contents, or image bytes.

See [Motion Assistant Security And Data Boundaries](ai_security.md) for provider
disclosure and safety boundaries. Normal automated tests use MockProvider and
consume no provider credits; live checks are explicit and require local SDKs
and credentials.
