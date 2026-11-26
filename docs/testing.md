# Testing

Run automated tests before submitting changes and perform focused GUI checks
for behavior that depends on rendering or interaction.

## Automated Suite

From a checkout, use the isolated runner so local application settings,
projects, caches, and XDG state cannot affect results:

```bash
python3 scripts/run_test_suite.py
```

The suite covers model adapters, IK and collision behavior, timeline semantics,
CSV playback, transaction recovery, cancellation and shutdown, visualization
lifecycles, transform-gizmo math, GUI controls, themes, status handling,
packaging contracts, and trajectory smoothing.

Run documentation validation separately:

```bash
python3 scripts/check_docs.py
python3 scripts/check_architecture.py
```

Lint with ruff (installed by the `dev` extra, `python3 -m pip install -e '.[dev]'`).
CI enforces syntax errors and unused or undefined names:

```bash
ruff check .
```

## Focused Tests

Use a test module while iterating:

```bash
python3 -m unittest tests.test_robot_viewer_timeline -v
python3 -m unittest tests.test_advanced_ik -v
python3 -m unittest tests.test_project_persistence.ResourceLocationTests -v
```

Choose the test that owns the changed contract rather than relying only on a
manual launch.

### Service-Extraction Compatibility

Before extracting Keyframe capture, export-source selection, or project
workspace services, run the compatibility modules through the isolated runner:

```bash
python3 scripts/run_test_suite.py --pattern 'test_workflow_compatibility.py'
python3 scripts/run_test_suite.py --pattern 'test_gui_workflow_compatibility.py'
```

These tests use synthetic motions and temporary project copies. They preserve
exact legacy Qpos/MuJoCo/DSMS/mjlab CSV bytes, DSMS elapsed-time scaling,
semantic G1 joint ordering, quaternion manifold samples, compiled qpos widths
for all bundled models, and sparse-target/dense-qpos v1/v2 project round trips.
An imported synthetic model also exercises FK capture and real MuJoCo
generation, without assuming G1's qpos width or modifying model assets.
GUI tests cover committed-versus-preview source selection, generated-versus-
editable export, workspace settings, and Commit Keyframe history.

Commit Keyframe auto-advance is covered by an ordinary passing regression:
one Undo removes the newly committed targets and restores the prior qpos
anchors. A commit at the timeline end is separately tested with Undo/Redo
assertions. The previous expected-failure marker was removed with the shared
Keyframe transaction fix.

The headless command and shared-service contracts can be checked with:

```bash
python3 scripts/run_test_suite.py --pattern 'test_agent_api.py'
python3 scripts/run_test_suite.py --pattern 'test_shared_motion_services.py'
```

They cover the complete author/repeat/generate/validate/accept/save/reopen/export
workflow, candidate rollback, review policy, stale revisions, provenance,
path escapes, incompatible exports, sampled intermediate collisions, and late
generation results. A subprocess blocks Qt, GUI, and OpenGL imports while
constructing and executing the local runtime. See the
[command catalog](agent_integration.md) for supported tools and remaining scope.

Use these modules with the existing project-persistence, export/import,
robotics-contract, and AI edit-session suites as the entry gate for changes
to shared motion services. Report known failures and
rendering skips separately from passes. Offscreen checks establish widget and
data behavior, not real OpenGL rendering or live provider success.

New agent features must preserve the current defaults: external control and
autonomous Agent mode off, explicit user review, and legacy interpolation and
export settings. Introduce configuration flags with those defaults when the
features are implemented; baseline preparation does not add placeholder
runtime settings or make provider calls.

### Motion Assistant

The v3.0 AI integration suite is deterministic and needs no provider account,
API key, or internet connection:

```bash
python3 -m unittest tests.test_ai_v3_integration -v
```

It drives real context building, strict ToolRegistry validation, semantic
tools, the detached AIEditSession, working-copy Orange preview sampling, and
atomic Accept/Discard through scripted MockProvider responses. Scenarios cover
contextual retiming, End Effector IK, protected user constraints, editable
multi-Keyframe plans, manual edit followed by refinement, cancellation, offline failure,
and rejection of arbitrary-code tool requests.

The v3.1 frame-selection boundary can be checked without Qt, OpenGL, or a
provider account:

```bash
python3 -m unittest tests.test_ai_frame_capture -v
```

It verifies the 4--8 frame bound, selected-interval and suspected-time hints,
and exact timestamp correspondence for original/candidate image pairs. The
GUI capture adapter adds the same timestamp as an image overlay and must run
on the GUI thread because it reads a `QOpenGLWidget` framebuffer.

Critique-only parsing, provider capability checks, cancellation, timeouts, and
the no-tool request boundary are covered by:

```bash
python3 -m unittest tests.test_ai_visual_critique -v
```

The one-shot visual planning and explicit verification contracts are covered by:

```bash
python3 -m unittest tests.test_ai_visual_refinement -v
```

These tests verify timestamped candidate frames, identical-time verification
pairs, a single combined observation/operation response, semantic ToolRegistry
execution, unchanged committed motion, and the absence of an automatic visual
loop.

Quota-control and development replay contracts are covered by:

```bash
python3 -m unittest tests.test_ai_gemini_provider -v
python3 -m unittest tests.test_ai_connection_cache -v
python3 -m unittest tests.test_ai_connection_probe -v
python3 -m unittest tests.test_ai_provider_replay -v
```

Conservative ownership, protection, metadata migration, and project round-trip
behavior are covered without a provider account:

```bash
python3 -m unittest tests.test_ai_metadata -v
python3 -m unittest \
  tests.test_robot_viewer_timeline.RobotViewerTimelineTests.test_project_workspace_round_trips_ai_motion_metadata \
  -v
```

Gemini and Claude live contract smoke tests are opt-in and perform four provider
requests: text, structured output, a non-executed tool request, and a tiny
generated-image vision check. They use GhostGUI's normal keychain/environment
credential lookup, print provider/model/SDK compatibility details, and never
print keys or raw provider responses:

```bash
python3 scripts/smoke_ai_provider.py gemini
python3 scripts/smoke_ai_provider.py anthropic
```

Pass `--model MODEL_ID` to check a different model. These commands consume live
provider quota. The **Live AI Provider Smoke** GitHub Actions workflow is also
available through `workflow_dispatch`; it is never triggered by a push, pull
request, or schedule. Normal CI does not require either provider key or consume
provider credits. Anthropic request and response conversion is covered without
network access by:

```bash
python3 -m unittest tests.test_ai_anthropic_provider -v
```

Provider comparison is likewise deterministic in CI:

```bash
python3 -m unittest tests.test_ai_provider_comparison -v
```

Prepare each comparison case from the same committed motion, selection, and
instruction, but give it a separate detached `AIEditSession`. The comparison
runner executes cases sequentially and reports normalized completion status,
semantic tool names and argument digests, tool success, edit authorship,
validation, and the resulting motion digest. Provider-native call IDs and prose
are deliberately excluded; token use and provider-turn counts are reported as
operational differences, not semantic quality. Live Gemini-versus-Claude runs
remain an explicit manual smoke test because they require both local SDKs and
credentials and can consume provider credits.

### Provider-request baseline

`RequestCountingProvider` measures calls at GhostGUI's normalized provider
boundary. The Phase 3 pre-refactor baseline was:

| User action | Normalized provider requests |
| --- | ---: |
| One semantic edit | 2 |
| Four-operation generation (one parallel tool batch) | 2 |
| Failed semantic tool followed by recovery | 3 |
| Critique-only | 1 |
| One visual refinement iteration plus final assessment | 4 |
| Two visual refinement iterations plus final assessment | 7 |
| Test Connection | 1 |

These are measured workflow calls to `LLMProvider.generate`, not estimates.
Provider-SDK transport retries below that boundary are deliberately excluded.
At that baseline, each semantic edit needed a tool-producing turn and a second
completion-summary turn. Each visual iteration added one structured comparison
request, and the bounded workflow ended with one read-only assessment request.

Phase 4 replaces the default text path with one structured planning request and
local `PlanExecutor` execution. The historical table above remains the measured
pre-refactor comparison point. Current default text counts are enforced for
plans containing 1, 4, and 12 operations:

| Current Phase 4 text action | Normalized provider requests |
| --- | ---: |
| One-operation semantic edit | 1 |
| Four-operation motion generation | 1 |
| Twelve-operation motion generation | 1 |

Operation validation, execution, rollback, motion validation, and the proposal
summary are local work and add no provider request.

Phase 5 adds one optional replacement-operation request after one or more local
operation failures:

| Current Phase 5 text action | Normalized provider requests |
| --- | ---: |
| Successful initial plan | 1 |
| Failed operation, successful repair | 2 |
| Failed operation, failed or malformed repair | 2 maximum |

The repair request contains compact failure and updated-context data rather
than the complete conversation or raw trajectory. There is no third autonomous
request. Partial successful work remains staged for human review when repair
cannot resolve every operation.

Phase 6 replaces the legacy visual compare/agent/summary loop with one
structured `VisualMotionPlanner` request followed by local `PlanExecutor`
execution:

| Current Phase 6 visual action | Normalized provider requests |
| --- | ---: |
| Critique-only | 1 |
| Visual refine | 1 |
| Explicit Verify visually after Visual refine | 2 total |

The Visual refine response contains timestamped observations and semantic
operations together. Local validation, execution, and proposal summaries do not
add requests. Verification uses identical-time original/candidate pairs and is
read-only. No automatic visual refinement iteration or final assessment runs.

Phase 7 reduces accidental development quota use:

| Phase 7 action | Outbound/provider requests |
| --- | ---: |
| Gemini request with default retry settings | 1 outbound attempt |
| First successful Test Connection | 1 provider request |
| Repeated identical successful Test Connection | 0 provider requests |
| Test after provider, model, or API key change | 1 provider request |

Phase 9 enriches the existing compact context without adding provider calls:

| Phase 9 action | Normalized provider requests |
| --- | ---: |
| Generate or refine with live editor selection | 1 |
| Generate with a local-operation repair | 2 maximum |
| Critique, Visual refine, or Verify visually | 1 per explicit action |

The first request contains the request-time UI snapshot. Local selection
resolution and context construction make no provider request.

Phase 10 changes only local semantic execution and adds no provider request.
For both `set_joint_angle` and `set_joint_group_angles`, tests compare every
reported affected logical Keyframe with MuJoCo forward kinematics from the
staged qpos. They also require one working-copy revision, unchanged committed
motion, and no mutation when an affected logical Keyframe is user-owned.

Phase 11 expands the local structural/kinematic motion validator and adds no
provider request. Tests cover positive finite duration, valid current/logical/
qpos Keyframe times, document and timeline model compatibility, qpos width and
finite values, Joint Angle limits, blocking collisions, logical TargetFrame
names, and same-time TargetFrame/qpos forward-kinematics consistency. Tool
results also assert `scope: structural_kinematic` and
`dynamic_feasibility_assessed: false`; no test or UI result describes the
candidate as dynamically feasible.

Phase 12 adds no provider request. Viewer tests drive both timeline scrubbing
and the existing playback clock against a staged qpos sampler, verify that the
committed/reference and Orange candidate poses use the same time, and assert
that committed qpos, document revision, editable current time, and Keyframes do
not change. Controller coverage verifies that the sampler reads the detached
`AIEditSession.working_document.qpos_timeline` and is removed on Discard.

Phase 13 adds no provider request. Model tests assert that every G1 semantic
group member is an actual compiled Joint Angle and that the combined `arms`,
`legs`, and `upper_body` groups preserve their documented composition. Semantic
tool inspection tests prove `RobotCapabilityContext` exposes the registered G1
groups without any G1-specific AI code.

Gemini transient-server retries remain available only through an explicit
`max_attempts` value; HTTP 429 never retries. Record/replay tests use synthetic
content and a temporary JSON store. They verify that files contain a
deterministic request fingerprint and caller-sanitized normalized response but
not prompt text, image bytes, credentials, or unsanitized response content.
Replay misses and corrupt recordings fail without a live fallback.

The AI regression suite also checks local instruction, response, tool-result,
output-token, and rendered-frame budgets. Comparison preflight failures must be
detected before any provider callback is invoked.

## Package Smoke Test

Build and inspect a wheel, then install it into a clean environment. Run the
smoke script from outside the checkout so source files cannot mask missing
package data:

```bash
python3 -m pip wheel . --no-deps --no-build-isolation --wheel-dir wheelhouse
python3 scripts/check_wheel.py --require-resources wheelhouse/*.whl
python3 -m venv --system-site-packages /tmp/ghostgui-wheel-smoke
/tmp/ghostgui-wheel-smoke/bin/python -m pip install --no-deps wheelhouse/*.whl
cd /tmp
/tmp/ghostgui-wheel-smoke/bin/python \
  /path/to/ghostgui/scripts/smoke_installed_package.py --load-model --gui
```

The smoke gate verifies the console entry point, all registered model sources,
theme and documentation resources, G1 compilation, visualization startup, and
clean GUI shutdown.

## Continuous Integration

`.github/workflows/ci.yml` runs on pull requests, pushes to the main branches,
a weekly schedule, and manual dispatch:

- **lint**: `ruff check .`. The other jobs wait for it.
- **test-package-visual** (Ubuntu): Python 3.10 and 3.13, plus 3.13 with the
  `[ai,agent]` extras so SDK and MCP tests run instead of skipping. Runs the
  guardrails and the isolated suite. On 3.13 without extras it also builds
  and inspects the wheel, smoke-tests the installed wheel and runs the Xvfb
  visual gate.
- **test-macos** (Apple silicon): Python 3.13 with extras, guardrails and the
  isolated suite.

Core dependencies have upper and lower bounds in `pyproject.toml`. CI installs
the newest releases inside them, so the weekly run catches upstream breakage.
Widen a bound only after the suite passes on the new release.

### Releases

Releases are published to GitHub Releases only. To cut one:

1. Set `[project].version` in `pyproject.toml`, for example `0.2.0`.
2. Rename the changelog's `## Unreleased` notes to `## [0.2.0] - YYYY-MM-DD`
   and start a new empty `## Unreleased` section.
3. Check locally with `python3 scripts/check_release.py --tag v0.2.0`, then
   push the tag: `git tag v0.2.0 && git push origin v0.2.0`.

`.github/workflows/release.yml` then checks that the tag, version and
changelog agree. It runs the full CI workflow, builds the sdist and wheel,
validates the wheel's resources, and installs it outside the checkout on
Ubuntu and macOS for a smoke test. Only after all of that passes does it
create the GitHub Release, with the changelog section as notes. Tags ending
in `aN`, `bN` or `rcN` become pre-releases.

## Headless And Visual Gates

The regular suite uses Qt's offscreen platform. CI additionally starts an Xvfb
display with Mesa software OpenGL and runs:

```bash
GHOSTGUI_VISUAL_TESTS=1 QT_QPA_PLATFORM=xcb \
  python3 -m unittest tests.test_visual_smoke -v
```

That test requires a valid OpenGL context, captures the composed window, checks
that it is nonblank and opaque, and compares stable toolbar, tab, and sidebar
structure. It skips outside the explicitly configured visual environment.

## Manual GUI Checks

### Shared Workflow

- Start GhostGUI and confirm the selected model renders.
- Edit an end effector and confirm only the orange preview moves.
- Use **Preview Path** and confirm no keyframe is created.
- Use **Commit Keyframe** and confirm the timeline advances by the configured
  keyframe interval.
- Edit another time and confirm the earlier keyframe remains unchanged.
- Generate, play, pause, scrub, and export the trajectory.
- Confirm preview opacity does not make the application window transparent.
- Confirm reset affects the active time only.

### Motion Clips

- Commit an `A → B` motion, use **Copy Motion Range…**, and confirm copying
  does not change project history, dirty state, or generated motion.
- Leave an uncommitted Orange preview visible while copying and confirm the
  Motion Clip contains only committed Keyframes and robot poses, including
  Joint Angles, not the preview or generated samples.
- At the `B` time, use **Paste Motion Reversed at Current Time** and confirm the
  result is `A → B → A`. Confirm the shared `B` seam is one Keyframe and
  no pose values or Joint Angles were mirrored or negated.
- Close the source seam, use **Paste Motion at Current Time**, and confirm the
  forward copy preserves relative timing. Confirm an open seam or another
  conflicting destination rejects the complete paste without changing either
  targets or committed robot poses.
- Choose a destination whose interval crosses existing motion without sharing
  an exact Keyframe time and confirm the interior overlap rejects the complete
  paste without changing editor, history, playback, or generated state.
- Copy a range whose boundaries fall between Keyframes and confirm its
  materialized logical targets match forward kinematics of the sampled
  committed robot poses.
- Use **Repeat Motion…** with an additional-copy count in both **Forward** and
  **Ping-pong** modes. Confirm Forward repeats the original order and Ping-pong
  alternates direction.
- Confirm each successful Paste or Repeat clears generated motion, expands the
  timeline when needed, and is restored by one Undo/Redo action.
- Switch robot models and confirm the model-specific Motion Clip cannot be
  pasted into the other model.

### Motion Assistant

- Launch without an API key and confirm all standard editing remains usable.
- Open Motion Assistant settings, verify the API key is password-masked, and
  test both session-only and system-keyring storage.
- Send a focused edit and confirm the user message and progress remain visible,
  the committed motion stays unchanged, and the Orange preview automatically
  shows the staged working copy.
- Confirm request progress appears as one compact list with a small status
  control to the left of each row, completed rows become checked, and the
  transcript follows the newest row automatically.
- Scrub across the complete candidate duration,
  and press **Play**. Confirm Orange follows the staged motion while the
  reference robot follows committed motion at identical times. Confirm
  scrubbing, pausing, and the disabled per-Keyframe actions do not change the
  committed motion or its editable time.
- Select Keyframe rows at 2.0 s and 3.0 s, apply “Make this section twice as
  slow,” and inspect a MockProvider request for
  `time_interval_seconds: [2.0, 3.0]`.
- Load a five-second G1 motion and ask “Repeat the motion by duplicating the
  first 5s.” Confirm the provider selects `repeat_motion`, the Orange preview
  becomes ten seconds long, every appended qpos Keyframe has the active model's
  complete width, and its values exactly match the corresponding source time.
- Mark both G1 foot Keyframes protected, then ask “Make the squat much deeper
  while keeping both feet planted.” Confirm the provider places
  `left_foot` and `right_foot` in the pelvis target's
  `locked_end_effectors`, the Orange preview lowers the pelvis, and both feet
  stay within 1 mm and 0.01 rad of their original poses. Confirm their exact
  logical Keyframes remain protected and human-authored.
- Ask to move one protected foot directly and confirm the request is rejected
  atomically with the foot name and Keyframe time visible in the error. Repeat
  with a complete-qpos replacement and confirm it cannot bypass protection.
- Select the right hand in the 3D view, apply “Move this higher,” and confirm the
  MockProvider context identifies both the logical frame and End Effector as
  `right_hand`.
- Switch to Joint Angles, manipulate one Joint Angle, and confirm its name (and
  one unambiguous model-defined joint group, when available) appears in the
  next request; switch back to End Effector mode and confirm stale Joint Angle
  context is omitted.
- With G1 loaded, inspect Motion Assistant context and confirm it advertises
  `left_arm`, `right_arm`, `arms`, `left_leg`, `right_leg`, `legs`, `waist`, and
  `upper_body`, with members matching the G1 model's Joint Angle names.
- Stage an AI Joint Angle edit at a time containing logical Keyframes and verify
  the Orange preview, qpos Keyframe, and FK-derived affected logical Keyframes
  describe the same pose. Confirm a user-owned or protected affected Keyframe
  rejects the whole operation without a qpos-only change.
- Validate a staged candidate and confirm the proposal calls the result
  structural/kinematic, not dynamically feasible. Deliberately test a wrong
  qpos width, non-finite value, out-of-limit Joint Angle, blocking collision,
  unknown logical TargetFrame, invalid time, model mismatch, and same-time FK
  mismatch; confirm each is rejected locally.
- Scrub the viewer timeline and move the camera while the provider request is
  running; confirm document-mutating controls remain unavailable. Trigger a
  toolbar-state resynchronization and confirm **Generate**, reset, clear, and
  editing actions remain disabled while **Play** stays available for candidate
  inspection.
- With an unaccepted candidate visible, send a normal new message and confirm
  the earlier result becomes **Superseded**, the new request starts from the
  committed motion, and no Generate step is required. Then choose **Refine
  preview**, send two refinements, and confirm each Orange result is compared
  against the immediately preceding candidate rather than the original one.
- Force local validation to fail after mutation and cancel another request
  during execution. Confirm both restore the exact pre-request candidate and
  that a later request never reads the failed attempt.
- Ask “Move the robot 10 cm to the left from 2 s to 4 s” on a sparse five-second
  motion with no authored Keyframes inside that interval. Confirm local boundary
  qpos Keyframes are sampled and edited without first pressing **Generate**.
- Use **Accept** and confirm the entire session is one Undo/Redo entry. Repeat
  with **Discard** and confirm committed motion does not change. After either
  action, confirm candidate sampling stops, Orange disappears, and the next
  request uses the newly committed motion as its reference.
- Cancel a request, remove network access, use an invalid key, and exercise a
  rate-limited response; confirm the error stays inside Motion Assistant.
- Run the same focused request with MockProvider and opt-in Gemini and Claude
  smoke configurations. Compare semantic tool results rather than provider-native
  response objects.

### Model Checks

- **G1:** confirm humanoid hand, foot, torso, and pelvis targets and detailed
  geometry.
- **Go2:** confirm twelve scalar leg joints, four foot targets, the ground, and
  COLLADA-derived visual geometry.
- **H2:** confirm the humanoid targets and bundled STL visuals.
- **Z1:** confirm base, wrist, and tool targets and six arm joints.
- **Generic manipulator:** confirm a synthetic nine-joint model exposes all
  Joint Angles while its selected arm chain excludes gripper-only joints.
- Switch away from a model and back; confirm its editor session is preserved.

### Import And Export

- Load a qpos file with the correct active-model width.
- Reject a qpos or trajectory with the wrong width or non-finite values.
- Import a DSMS reference folder and confirm `time.csv` and
  `qpos_<dof>dof.csv` are paired automatically, timestamps are preserved, and
  mismatched sample counts or active-model DoF are rejected.
- Import a G1 29-DoF mjlab CSV at `0.01 s` and another selected source sample
  interval; confirm `x, y, z, w` is converted to MuJoCo `w, x, y, z`, named
  joints return to compiled qpos addresses, and incompatible models are blocked.
- Export a committed pose and confirm an uncommitted orange preview is absent.
- Export MuJoCo, DSMS, and mjlab trajectories; confirm DSMS creates two files,
  both specialized formats apply Export interval to the current trajectory, and
  mjlab is limited to the G1 29-DoF contract.
- Export DSMS at `0.50×` and `2.00×`; confirm elapsed timestamps and reported
  duration/frequency scale correctly while qpos rows and sample count remain
  unchanged. Reject zero, negative, and non-finite speeds.
- Confirm `convert_ghostgui_to_dsms.py` and `ghostgui_to_mjlab.py` remain
  directly runnable from the terminal, including DSMS `--speed`.
- Import a model with relative meshes.
- Import a schema-2 model profile and confirm fixed/floating base policy,
  logical frames, End Effectors, joint groups, and passive-joint influence.
- Exercise the mesh-folder retry path for an unresolved model asset.
- Commit two redundant seven-joint G1 arm postures, generate motion, and confirm
  every generated anchor reproduces the complete committed qpos exactly.
- Confirm an off-grid committed Keyframe is rejected with an Export interval
  alignment message and a generic model cannot use the G1 analytic fallback.

### Path Independence

Launch the compatibility script from a different working directory:

```bash
cd /tmp
python3 /path/to/ghostgui/scripts/run_gui.py --model go2
```

Registry and model paths should remain anchored to the checkout.

## Documentation Checks

Documentation validation should reject:

- broken relative links;
- missing linked files or anchors;
- more than one level-one heading per public page;
- legacy user-facing workflow terminology;
- undocumented public pages;
- trailing whitespace.

## MCP Transport And Rendering

With the optional agent extra installed, run:

```bash
python scripts/run_test_suite.py --pattern test_mcp_server.py
```

These tests use the actual MCP SDK client over subprocess stdio, including the
installed console entry point, catalog/resources/prompt, a nonconstant motion
workflow, read-back of exported motion, malformed inputs, path rejection,
unsupported formats, PNG delivery, stdout isolation, and EOF shutdown. The
deterministic renderer exists only in tests and cannot be enabled by a server
flag. Real MuJoCo rendering has separate local and stdio probes: environments
without a usable graphics connection explicitly skip these, while deterministic
image transport remains required. No test sends a funded model request.

Treat transport, real-rendering, and live-Claude acceptance as separate gates.
On macOS, sandboxed execution may report an invalid CoreGraphics connection
while normal graphics access succeeds. A rendering skip is not a passing visual
acceptance result.

## GUI Attachment

```bash
python scripts/run_test_suite.py --pattern test_agent_bridge.py
```

Loopback socket access is required for this gate. Tests cover opt-in defaults,
owner-only discovery, wrong tokens, competing clients, a real attached MCP client,
non-bypassable GUI approval, worker/GUI candidate isolation, dirty-project and
model transitions, stale/protected acceptance, disconnect rollback, timeout and
shutdown callback suppression, capture restoration, and one-entry Undo/Redo.
Run the normal full suite as well. Native visual acceptance must separately
inspect a fully rendered robot, the Orange preview, the external controls,
actual image capture and Accept/Undo/Redo; offscreen Qt has no usable canvas.
No live model call is needed.

## Command Bar And Registry

Network-free suites cover the registry and golden MCP snapshot
(`test_command_registry`), GUI coverage and exemptions (`test_command_coverage`),
candidate timeline commands (`test_command_motion_ops`), dialog-free execution and
GUI/agent parity (`test_command_dialog_free`), the streaming provider
(`test_agent_provider`), the loop (`test_agent_loop`), the offscreen bar
(`test_agent_command_bar_ui`) and red-team, cache-stability and CLI checks
(`test_agent_security`). Live checks are manual:
`scripts/smoke_agent_loop.py --i-understand-this-spends --max-cost-usd 0.50`.
