<p align="center"><b>English</b> | <a href="README.zh-TW.md">繁體中文</a></p>

# so101_robotic_agent

A table-clearing agent for a real SO-101 arm. The user gives a task in one sentence; the system repeats
"look at the table → choose the next object → pick and place" until the task is done. It runs on a Jetson Thor,
with three models that each do one job:

| Role | Model | Input | Output |
|---|---|---|---|
| Look at the table | SAM 3 (`sam3_judge.py`) | one side-camera picture, one text prompt per kind of object | which kinds are still on the table |
| Understand the task, choose the next step | Qwen (Ollama, `planner/goal_planner.py`) | the task text and the table state (**text only, no picture**) | the next object to pick, or "done" |
| Move the arm | pi0.5 (policy server in `~/pi05_inference`) | side and wrist cameras, joint angles, one sentence | joint targets |

In the original version Qwen judged the table from the picture itself (tag `vlm-judge-20261204`). In this version
SAM 3 judges the table and Qwen only reads text. See [Evaluation](#evaluation) for the comparison.

## Architecture

![System architecture](docs/architecture.png)

**Figure 1. System architecture.** (a) At the start of a task, Qwen turns the user's sentence into a goal *G*: the
container each kind of object goes to, or "leave it". (b) Then, every round: with the arm at its start pose the side
camera takes one picture; SAM 3 finds each kind of object from its text prompt, and rule-based filters turn the result
into the table state *S*. Qwen reads only *S*, *G* and the earlier attempts and chooses the next object. The code puts
it into the fixed sentence used in training and hands it to pi0.5. When the gripper opens over a container (or time runs
out) the arm returns to the start pose and the next round begins. Dashed lines exist only when "fixed object types" is
switched off: SAM 3 also finds things that are not in the list, and Qwen names each new one from a close-up.
The figure is drawn by `docs/make_architecture.py`.

## Scene

![Scene](docs/media/scene.jpg)

**Figure 2. The scene and the camera views.** A table covered with a green cloth holds five kinds of object: scalpel,
syringe, glass (dropper) bottle, gauze and cotton ball; the red sharps box and the blue basket stand behind them.
(a) Full view of the fixed side camera (RealSense D435i); this is what pi0.5 sees. (b) The wrist camera on the gripper.
(c) The picture given to SAM 3: only the table region marked in the settings (the inside of the box and the basket is
hidden), with the masks and scores it found.

![One task, round by round](docs/media/rounds.jpg)

**Figure 3. One real task, round by round** (2026-12-09, task "清空桌面" / "clear the table", weights
`pi05_simold979_simnew901_real500x2_14000steps`, finished in 112.8 s). Each panel is the table as SAM 3 saw it in that
round; below it is the step Qwen chose. The task is declared done when the count goes from 5 to 0.

![Teleoperated demonstrations](docs/media/demo_teleop.gif)

**Video 1. The five tasks** ([mp4](docs/media/demo_teleop.mp4)). Left: side camera; right: wrist camera; 2× speed.
These are **teleoperated demonstrations** from the training set `real_500` (one episode per task), shown to illustrate the
scene and the motions. They are **not recordings of the agent acting on its own**: the platform currently stores only
the still picture of each round, not the execution.

## Quick start

    ./start.sh                              # real arm, http://100.119.202.45:8771/ (Tailscale address)
    DRY_RUN=1 UI_PORT=8772 ./start.sh       # no arm: a still picture, every command "runs" for 6 s; SAM 3 and Qwen are real
    DRY_RUN=1 DRY_RUN_IMAGE=<jpg> UI_PORT=8772 ./start.sh     # choose the still (e.g. runs/<time>/judge_001_full.jpg)
    JUDGE=vlm ./start.sh                    # back to Qwen judging the table from the picture

- There is no login: every device in the tailnet can open the page and move the arm.
- Only one program can use the arm at a time. Connecting is refused while another one (the `thor_deploy` console,
  a second copy of this agent) still holds it.
- After the Thor reboots, `/dev/ttyACM0` needs its permission again: `sudo chmod 666 /dev/ttyACM0`.
- The SAM 3 weights go in `weights/sam3/` (facebook/sam3, gated on Hugging Face); they are not in this repository.

### Voice input

The microphone button next to the input box uses the browser's speech recognition (Chrome / Edge / Safari; Chrome
does the recognition on Google's servers, so it needs the internet). The result only fills the input box; you still
press Enter to send it. Browsers allow the microphone only on https or localhost pages, so set up forwarding once:

    sudo tailscale serve --bg --https=8443 http://127.0.0.1:8771      # restored at boot; undo: sudo tailscale serve reset

Then open `https://miislab.tail1a9a98.ts.net:8443/` (the port is `https_port` in config.json). Only devices in the
tailnet can reach it.

## Using the web page

1. **Connect**: choose the weights → "連線手臂" (connect). The page checks the arm and the cameras → starts the policy
   server (about 3.5 minutes if it is not running yet) → moves the arm slowly to the start pose → waits. To change
   weights, disconnect first.
2. **Agent tab**: type a task and send it. Every round shows the table as SAM 3 saw it (masks and scores), the
   judgement, and the sentence pi0.5 is asked to carry out. With "YOLO mode" off (the default) every action needs a click
   on "執行" (run) before the arm moves; with it on, actions run without asking. It can be switched during a task.
3. **pi0.5 test tab**: two container buttons per kind of object (the filled one is the trained combination). A click
   sends that sentence straight to the policy, without Qwen. A free-text sentence can be sent as well. The arm returns
   to the start pose when the gripper opens or time runs out.
4. **Experiment tab**: see [Experiment records](#experiment-records).
5. **Stop**: "停止並回原位" (stop and return) at the top right, or Esc. "強制中斷" (force stop) is the same as Ctrl+C.

The page text is in Traditional Chinese. An architecture page (`docs/index.html`) is served at `/docs`.

## What happens in one round

    Judge    arm at the start pose, one side-camera picture → SAM 3: which listed kinds are still on the table
             (the containers are not inspected: what is not found counts as put away)
    Choose   Qwen reads the table state and the goal (text only) and picks the next kind among those that are
             on the table and wanted by the task
    Act      the code builds the training sentence "Pick up the <name> and place it in the <container>",
             then /subtask <sentence> + /start
             the gripper closes and later opens "over a container" → a few more seconds → end; or timeout;
             or the user ends the attempt
    Reset    /reset (lerobot brings the arm back to the start pose) → judge again

The task is done when nothing it asks for is on the table. Several objects of one kind need no special handling:
as long as one is found on the table, the agent keeps picking.

## Judging the table (SAM 3)

One pass of the image encoder per picture, then one decoder pass per prompt. Five prompts take about 0.5–0.75 s on
the Thor. The settings are in `judge` in `config.json`:

| Object | Prompt | Threshold |
|---|---|---|
| knife (scalpel) | `long thin metal tool` | 0.78 |
| syringe | `syringe` | 0.5 |
| glass bottle | `dropper bottle` | 0.4 |
| gauze | `white cloth` | 0.45 |
| cotton ball | `cotton ball` | 0.5 |

SAM 3 scores names such as "scalpel", "gauze" or "glass bottle" at almost 0, so the prompts describe shape and
material instead. **New objects need their own prompt and threshold.**

Three rules are applied to the instances it finds (`sam3_judge.py`):

- **Threshold**: an instance counts as "on the table" when its score reaches the threshold of its kind.
- **One mask, one kind** (`_exclusive`): when the masks of two kinds nearly coincide (IoU ≥ 0.6), only the better
  score is kept. A syringe also scores 0.6 for `dropper bottle`.
- **Nothing along the border** (`drop_border`): an instance with half or more of its mask within 8 px of the border of
  the visible region is dropped. A container's rim or the robot's base poking into the picture is not a thing on the
  table; a white strip at the right edge scores 0.36–0.69 for `white cloth` and would keep the gauze "on the table"
  after it is gone. Measured with the real region polygon: such false instances have 69–100 % of their mask along the
  border, real objects partly cut off at the bottom edge at most 27 %.

The picture of every judgement is saved as `runs/<time>/judge_NNN_sam3.jpg`; that is the one shown on the page.

### Open list (fixed object types off)

"固定物件類型" (fixed object types) in the settings is on by default: only the listed kinds are handled, everything
else is ignored. When it is off, the list is only the starting list:

1. Every round SAM 3 also runs the generic prompt `small object` (≥ 0.72). What remains after removing the masks that
   already count as a listed kind, and the instances along the border, are the things that are not in the list.
2. Qwen is asked only when a **new** thing appears: it gets the whole picture (the thing marked with a white box) and
   a close-up, and only has to name it. A name whose head noun is a container, the table or the robot is ignored
   (`red box` is a box, `box cutter` is not). A second object of a listed kind is called `second knife`.
3. Its container comes from the task text (next section).
4. From then on it is tracked by **position**, not by name: a thing nobody is handling is the same thing only if it
   is found within 80 px of where it was.

Only the round in which a new thing appears takes longer (about 10 s per thing); the other rounds are as fast as with
the fixed list. pi0.5 was never trained on sentences for those objects and may fail to pick them up.

## Understanding the task (Qwen)

At the start Qwen turns the sentence into a goal (`parse_task`): the container for each kind of object, and
constraints such as order, counts and "do not touch". No container is stored per kind anywhere; the sentence decides.

- **The sentence names a container** ("put the scalpel in the blue basket"): that is what happens.
- **The sentence names no container** ("put the scalpel away", "clear the table"): the container follows the scene's
  standing instruction (`task` in config.json: sharp objects to the red box, the rest to the blue basket), but only
  for the objects the sentence asks for. The code asks Qwen one more question, "which objects does this task ask to
  move" (`task_scope`); everything else is left alone.
- **Things outside the list** (open list): the user's own sentence decides first ("put the scissors in the blue
  basket"); the standing instruction is used only when the sentence asks for the thing but gives it no container.
  This depends on Qwen's name matching the sentence: a thing that gets a different name is treated as not asked for.

With fixed object types on, a task about something that is not in the list stops with an error that points to this
switch.

The planner model is `qwen3.8:27b` (default) or `qwen3.5:9b` (`vlm.models` in config.json), both served by Ollama on
the Thor. Starting a task unloads the one that is not selected.

## When an attempt ends

An open gripper does not always mean the object was placed: when something slips, pi0.5 opens and grasps again. The
test is the shoulder_pan angle at the moment the gripper opens (`release_zones` in config.json). In the 500 real
episodes the final release happens at 35–47° over the red box and 58–75° over the blue basket, while every grasp pose
(−37° to 26°) and all 85 mid-episode re-grasps lie below that range. So only an opening inside those two ranges ends
the attempt; an opening anywhere else is recorded as a re-grasp and the attempt goes on until the timeout. A release
over the wrong container (told "red box", opened over the blue basket) is noted in the result.

If the containers stand somewhere else than in the training data, `release_zones` has to follow. The settings can
switch this test off (back to "any opening ends the attempt").

## Settings ("⚙ 設定" at the top right)

- **Fixed object types**: see [Open list](#open-list-fixed-object-types-off).
- **The object kinds**: only "which things exist" is fixed here (Chinese label, English name). Kinds can be added,
  removed and renamed; they are saved to `objects.json`, and "還原預設" restores the five in config.json. A kind
  without a prompt of its own is searched by its English name.
- **Visible region**: click a polygon (at least 3 points) on the side-camera picture. Everything outside is greyed out
  and cropped, so SAM 3 and Qwen see only the inside; this keeps the contents of the basket and the box out of view.
  The picture pi0.5 sees is not affected. The full picture is saved as `runs/<time>/judge_NNN_full.jpg`.
- **Photo pose**: when on, the arm moves to a set pose after every attempt, the picture is taken there, and only then
  does it return to the start pose; pi0.5 still starts from the start pose. There is a "test" button. The default
  angles (`photo_pose` in config.json) are estimates.
- Region and photo pose are stored in `view.json`. The move is made by `rollout_agent.py` while the policy is not running.

### Execution parameters (page, or `timing` in config.json)

| Parameter | Default | Meaning |
|---|---|---|
| attempt_timeout_s | 45 | longest duration of one attempt, in seconds |
| grip_delta | 12 | the gripper value (0–100) this far below the attempt's maximum counts as "closed"; rising this far again counts as "open" |
| release_delta | 6 | over a container, an opening of this much from the tightest value (held 0.3 s) counts as a release. Cotton ball and bottle often open only 3–10, which grip_delta would miss |
| box_dwell_s | 8 | holding something over a container this long without a release ends the attempt; so does leaving the container after reaching it |
| release_s / post_release_s | 1 / 2 | how long the opening must last; then the policy runs a little longer (so the arm leaves the box) before the reset |
| home_s | 1.5 | duration of the return to the start pose (0.8–5) |
| settle_s | 0.8 | wait after the return before the picture is taken |
| max_attempts_per_object | 6 | a kind still on the table after this many attempts is given up |
| max_attempts | 20 | limit on attempts for the whole task |

`scene_note` is a sentence about the scene used only with `JUDGE=vlm` (it goes into the question Qwen answers from
the picture).

## Changing the weights

- The menu lists `~/pi05_inference/*.yaml` and `servers/*.yaml`.
- New weights: put the checkpoint folder in `~/Desktop/so101_pi05_finetune_20261201/` (it needs `model.safetensors`
  and `config.json`) and reload the page (a yaml is generated; its port continues after the highest one in use).

## Training data and weights

The data and the weights are too large for this repository (about 7 GB of data, 62 GB of weights). They are on the
lab NAS under `Student_Work/Sean/so101/`. Two of them are also on Hugging Face, in private repositories (access has to be
granted by the owner):

- the real data `real_500`: [`op23756778/so101_5tasks_real500`](https://huggingface.co/datasets/op23756778/so101_5tasks_real500) (dataset; `robot/` holds the follower calibration and the start pose)
- the checkpoint in use: [`op23756778/pi05_so101_simold979_simnew901_real500x2_14000steps`](https://huggingface.co/op23756778/pi05_so101_simold979_simnew901_real500x2_14000steps) (model)

### Data (`so101/data/`)

Everything is in LeRobot v3.0 format at 10 Hz, with cameras `observation.images.third` / `.wrist` (640×480) and a
6-D joint vector (`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`; the first five in
degrees, the gripper 0–100).

| Folder | Content | Episodes / frames | Size |
|---|---|---|---|
| `real_500` | teleoperated demonstrations on the real arm, 100 per task for 5 tasks (includes the 50 of `real_50`) | 500 / 67,088 | 621 MB |
| `real_50` | the first 50 episodes (10 per task); contains the follower calibration `so101_calibration/` | 50 / 8,717 | 79 MB |
| `sim_old_979` | Isaac Sim, collected automatically by an IK script, successes only; start pose differs from the real arm | 979 / 288,883 | 3.3 GB |
| `sim_new_901` | the same, with start pose, joint limits and gripper scale aligned to the real arm | 901 / 259,391 | 2.9 GB |
| `sim_scene` | the simulation scene `so101_box_scene.usdz` | – | 65 MB |

The five tasks of `real_500` (one episode = leave the start pose, pick the object, put it in the container, open the
gripper):

| Episodes | Task sentence | Median length |
|---|---|---|
| 0–99 | Pick up the syringe and place it in the red box | 11.2 s |
| 100–199 | Pick up the glass bottle and place it in the blue basket | 12.8 s |
| 200–299 | Pick up the gauze and place it in the blue basket | 14.3 s |
| 300–399 | Pick up the cotton ball and place it in the blue basket | 13.8 s |
| 400–499 | Pick up the knife and place it in the red box | 11.9 s |

The simulated data covers only the syringe, the dropper bottle and the scalpel handle; there is no simulated gauze or
cotton ball.

### Weights (`so101/weight/`)

All are full fine-tunes of `lerobot/pi05_base` (lerobot 0.7.1, bfloat16, image augmentation on, effective batch 128,
learning rate 5e-5), predicting 50 steps (5 s) at a time. Each folder is a checkpoint that loads as it is
(`model.safetensors`, 9.35 GB, with the config and processor files and `train.log`).

| Folder | Training data | Steps | Final training loss |
|---|---|---|---|
| `pi05_real50_1200steps_20261201` | real 50 | 1,200 | 0.012 |
| `pi05_simold450_real50x8_3000steps_20261201` | old sim 450 + real 50 ×8 | 3,000 | 0.006 |
| `pi05_real500_6000steps_20261202` | real 500 | 6,000 | 0.007 |
| `pi05_simold979_real500x2_9000steps_20261202` | old sim 979 + real 500 ×2 | 9,000 | 0.005 |
| **`pi05_simold979_simnew901_real500x2_14000steps_20261202`** | old sim 979 + new sim 901 + real 500 ×2 | 14,000 | 0.004 |
| `pi05_simnew901_real500x2_9000steps_20261203` | new sim 901 + real 500 ×2 | 9,000 | 0.005 |
| `pi05_simold979_simnew901_only_11000steps_20261203` | old sim 979 + new sim 901, no real data (ablation) | 11,000 | 0.003 |

- The one in bold is used on the arm at present (policy server config `server_allsim.yaml`); the task in Figure 3 ran with it.
- "×8" and "×2" are how many times the real data is repeated in a mixed dataset, to bring its share of the frames to
  about one third.
- The loss is the training loss; no validation set was held out. It cannot be compared across datasets and says
  nothing about success on the real arm.
- Inference needs the follower calibration used for recording (`data/real_50/so101_calibration/my_follower.json`).
- Details per checkpoint (training machine, SHA-256, differences in data conversion) are in `so101/weight/README.md` on the NAS.

## Experiment records

Experiment tab: enter the task text and the number of objects on the table and press "開始一次試驗" (start a trial).
The agent runs in YOLO mode and writes one record to `experiments.json` at the end: weights, objects done / total,
total time, number of commands, how it ended, planner model.

- Statistics are kept per pi0.5 weights: number of trials, share of trials with everything done, object completion
  rate, mean time.
- The number done is counted from the side camera (was on the table, is not at the end); the inside of the containers
  is not seen. Correct the number in the table when something went into the wrong container or fell off the table.
- Notes can be added, single records deleted, and a CSV downloaded (`/api/experiments.csv`). Pictures and the course
  of each trial are in `runs/<time>/`.

## Evaluation

The question is always "is each of the five kinds still on the table"; a picture is right only when all five are right.

**Offline, on the labelled pictures of 2026-12-04** (details and caveats in [`docs/SAM3_EVAL.md`](docs/SAM3_EVAL.md), in Chinese):

| Test | SAM 3 | Qwen 3.5 9b | Qwen 3.8 27b |
|---|---|---|---|
| Unchanged pictures (128) | 128 | 128 | 122 |
| Clutter (27) | 12 | 16 | 5 |
| Time per judgement | 0.5–0.75 s (Thor) | 2.5 s | 4.1 s |

**Pictures from the real arm, 101 judgements on 2026-12-08–09** (39 with a scalpel): the scalpel's presence was judged
correctly in 92 (`silver knife`) → 101 (`long thin metal tool`). One later task that was not used for choosing the
prompt: 7 of 7.

Read these numbers with care:

- SAM 3's prompts and thresholds were chosen on the same pictures, so the numbers favour SAM 3.
- Clutter is the weak point: a transparent glove is taken for gauze, and pictures with a box cutter or pliers get a
  false cotton ball. Most errors are false reports, which make the agent send a command for an object that is not there.
- A screwdriver scores 0.70–0.73 for `long thin metal tool`, not far below the threshold of 0.78 (box cutter 0.53,
  scissors 0.44).

To repeat the offline evaluation:

    ~/pi05_inference/venv/bin/python eval_sam3.py          # writes every instance's score to eval_sam3/*.json
    python3 score_sam3.py eval_sam3 <labelled folder _vlm_accuracy_20261204> \
        --prompts "knife=long thin metal tool,syringe=syringe,glass bottle=dropper bottle,gauze=white cloth,cotton ball=cotton ball" \
        --thresholds "knife=0.78,glass bottle=0.4,gauze=0.45"

The offline evaluation applies "one mask, one kind" but not the border rule (the polygon of the visible region was
not stored with those pictures).

## Files

    app.py              web server + agent loop (task understanding, open list, end-of-attempt test)
    sam3_judge.py       SAM 3 table judge: detection, mask exclusivity, border rule, unlisted things, annotated picture
    planner/            goal_planner.py (goal parsing and choice), base.py (model backends, including Ollama)
    rollout_agent.py    wrapper around lerobot-rollout: keeps the camera pictures fresh while the arm is still
    index.html          the web page
    config.json         task, objects, prompts and thresholds, Qwen, arm and cameras, timing
    arm_pose.py, poses/start.json    start pose
    eval_sam3.py, score_sam3.py      offline evaluation
    docs/               architecture.png / .svg, make_architecture.py, media/, SAM3_EVAL.md, index.html (the /docs page)
    servers/            a yaml is generated here for a checkpoint folder that has none
    runs/<time>/        per task: the pictures of every judgement (_full / _third / _wrist / _sam3), history.json, metadata.json

## Known limits

- Which container an object went into is not verified; one that falls off the table or is hidden also counts as put away.
- An object completely covered by another is not found by SAM 3 and counts as put away.
- Prompts and thresholds were chosen for these objects, this green cloth and this camera position.
- Tracking in open-list mode during real pick-and-place is not fully verified: a thing nobody is handling that gets
  pushed more than 80 px is taken for a new thing and named again.
- `/reset` goes straight back in joint space; returning while the gripper is still inside a box can hit the box, which
  is what `post_release_s` is for.
- Qwen 27B takes about 17 GB of memory. With several policy servers running the Thor gets tight; stop the ones not in use.

## Contributors

- HSIANG YU-HSIANG 向宇翔 ([@seannnnnn1017](https://github.com/seannnnnn1017))
- ZHONG ZI-HENG 鐘子恒 ([@Zhong-Zi-Zeng](https://github.com/Zhong-Zi-Zeng))
- DAI LI-HONG 戴立紘 ([@lihong0324](https://github.com/lihong0324))
- LAI GUAN-RU 賴冠儒 ([@GuanRuLai](https://github.com/GuanRuLai))
- KYLE HSU ([@Kylehsu0225](https://github.com/Kylehsu0225))

## Change log

- **2026-12-09** Scalpel prompt `silver knife` ≥ 0.2 → `long thin metal tool` ≥ 0.78. A scalpel that mirrors the red
  box (it looks dark red) or lies against the bottle scored only 0.00–0.15 with the old prompt, and the task was
  declared done with the scalpel still on the table. Of 36 prompts tried, the ones that name the object (scalpel,
  surgical knife) score almost 0.
- **2026-12-09** The border rule also applies to the five listed kinds. The first threshold, 20 %, also dropped a gauze
  lying at the bottom edge of the picture (22 %); it was changed to 50 % the same day. Measure this share with the
  polygon in `view.json` and the `_full.jpg` picture; estimating the visible region from the grey area underestimates it.
- **2026-12-08** A task without a container handles only the objects the sentence asks for (before, "put the scalpel
  away" put everything away); things outside the list take their container from the user's sentence.
- **2026-12-08** Open list rebuilt: SAM 3 finds things with a generic prompt, Qwen only names them, tracking is by
  position. In the first design Qwen listed names and SAM 3 searched for them, which missed an earbud case (merged
  with "earbud"), a box cutter (called scissors, then its score fell below the threshold; or taken for the listed
  knife) and a bottle cap (called cotton ball).
- **2026-12-08** SAM 3 replaces Qwen for looking at the table; voice input; pressing "stop" right after an action ends
  no longer waits 60 s.
- **2026-12-04** Original version: Qwen judges the table from the picture (tag `vlm-judge-20261204`).
