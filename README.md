# Mini Physical AI

A 7×7 MiniGrid environment and breadth-first search (BFS) expert for natural-language commands. The demonstrations run navigation, pickup, and transport commands from the same initial layout.

## Project layout

```text
mini_physical_ai/     Python package and command dispatcher
├── cli/              Dataset generation, demos, training, and evaluation commands
├── envs/             MiniGrid environment, BFS expert, and demonstration replay
├── datasets/         Expert transitions, world state labels, and WAM windows
├── models/           VLA, WM, WAM, shared encoders, and WM planning
├── training/         Supervised training and forecast metrics
└── evaluation/       Shared MiniGrid rollouts and task metrics
data/
├── examples/         Saved demo archives
├── expert/           Expert training, validation, and test splits
└── wm/               Scene labels and action-conditioned outcomes
runs/                 Checkpoints, metrics, and the comparison GIF
```

## Run the demos

Python 3.10 or later is required. Run these commands from `/home/jobalchi/mini_physical_ai`.

```bash
source ~/venvs/venv_PHAI/bin/activate
python -m pip install -r requirements.txt
python -m mini_physical_ai --help
python -m mini_physical_ai demo
```

The output shows the action sequence, result, and initial layout ID for each command. By default, the script runs `Go to the red ball.`, `Pick up the blue box.`, and `Move the red ball to the green area.` Use `--command` to run one command or `--output` to save the demonstration transitions.

```bash
python -m mini_physical_ai demo --seed 12 --command "Move the red ball to the green area."
python -m mini_physical_ai demo --seed 0 --output data/examples/replay.npz
```

## Environment and expert

- `Go to the {color} {object}.` succeeds when the agent stands adjacent to and faces the target object.
- `Pick up the {color} {object}.` succeeds when the agent picks up the target object. Picking up another object ends the episode in failure.
- `Move the {color} {object} to the green area.` succeeds when the agent picks up the target and drops it on the green tile. Picking up another object or dropping the target on another tile ends the episode in failure. If the tile is blocked, the agent keeps carrying the object.
- The observation is a top-down RGB image of the 7×7 board. A green outline marks the destination, and the leftmost tile in the bottom row shows the carried object. The array shape is `(64, 56, 3)`.
- BFS tracks the agent's position, heading, and whether it is carrying the target object. The action IDs are `left=0`, `right=1`, `forward=2`, `pickup=3`, and `drop=4`. After pickup, a transport plan can pass through the tile where the object started.
- Every layout contains a red ball, a blue box, and distractors that share a color or object type with those targets. The seed determines which green or yellow object appears. Commands that refer to one of those objects require it to be present in the layout.

## Demonstration data

Each array in the `.npz` archive follows the same transition order. The fields are `image`, `command`, `action`, `next_image`, `reward`, `terminated`, `truncated`, `episode_id`, `step_idx`, `seed`, and `layout_id`. The reward is `1` on success and `0` otherwise. An episode ends with `terminated=True` on success or failure, or `truncated=True` when it reaches the step limit.

## Generate the expert dataset

```bash
python -m mini_physical_ai generate-expert --transitions 7500 --seed 0 --output-dir data/expert-new
```

The generator records one successful BFS episode for each of the three tasks on every initial layout. It chooses three distinct target objects from those available on the board. The transition count may slightly exceed the requested minimum because collection finishes the last layout. The seed controls both collection and the split.

The output directory contains `train.npz`, `val.npz`, and `test.npz`, with approximately 80%, 10%, and 10% of the layouts, respectively. Episodes stay intact, and all episodes with the same `layout_id` stay in one split. The ID incorporates the initial board, agent pose, and green destination. Each archive uses the demonstration schema above. `metadata.json` records the number of layouts, episodes, transitions, and unique commands, along with per-task and per-action counts.

## Train and evaluate the VLA baseline

Activate `venv_PHAI`. To install the CPU build of PyTorch, run the following command.

```bash
python -m pip install -r requirements-vla.txt 'torch==2.10.0+cpu' --index-url https://download.pytorch.org/whl/cpu
```

For a compatible NVIDIA GPU and driver, install the CUDA 12.6 build.

```bash
python -m pip install -r requirements-vla.txt 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
```

The policy uses a three-layer CNN, word embeddings and a GRU, FiLM conditioning, and a five-action MLP head. Training uses behavior cloning with cross-entropy on `image`, `command`, and `action`. The vocabulary is built from `train.npz`. During a rollout the policy takes the action with the highest score, observes the resulting frame, and predicts again.

```bash
python -m mini_physical_ai train-vla --data-dir data/expert --output-dir runs/vla-new --device auto
python -m mini_physical_ai evaluate-vla --checkpoint runs/vla-new/best.pt --split test
```

Training chooses `best.pt` by validation rollout success rate, with validation action accuracy as the tie-breaker. Epoch metrics are saved in `history.json`. Use a new `--output-dir` for another training run. `--device auto` selects CUDA when available. Use `--device cpu` or `--device cuda` to select it explicitly.

Evaluation reports action accuracy and per-action recall on expert observations, then runs the policy from each held-out initial state to measure task success and timeouts. The same-layout pickup evaluation runs two `Pick up` commands targeting different objects on each board and counts how often both succeed.

- `mini_physical_ai/models/language.py` tokenizes commands and builds the training vocabulary.
- `mini_physical_ai/datasets/expert.py` loads expert transitions and initial states for evaluation.
- `mini_physical_ai/models/vla.py` implements the policy network.
- `mini_physical_ai/training/action.py` runs supervised batches and computes action metrics.
- `mini_physical_ai/evaluation/rollout.py` runs the policy in MiniGrid and summarizes task outcomes.

## Train and evaluate the World Model with planning

Use the same Python environment and PyTorch installation as the VLA baseline.

```bash
python -m mini_physical_ai generate-wm-data --expert-dir data/expert --output-dir data/wm-new
python -m mini_physical_ai train-wm --data-dir data/wm --output-dir runs/wm-new --device auto
python -m mini_physical_ai evaluate-wm --checkpoint runs/wm-new/best.pt --split test
```

`generate-wm-data` reconstructs the expert episodes and branches from each observation to try all five actions. The source split determines the split for every new transition. The resulting data includes simulator labels for tiles, agent pose, carried object, and destination, along with observed turns, movement, and object transfers for each candidate action.

The World Model has two learned components. `TilePerception` decodes the RGB observation into a scene. `LocalDynamics` predicts the effects of a candidate action from the front tile category and carrying status. Training deduplicates local examples, and the sum of the two validation losses selects the checkpoint. At evaluation time the planner receives only the RGB image and command. It parses the task template, searches over states predicted by the dynamics model, and replans after each action. If the search finds no path, the policy turns left and tries again from the next observation.

The report includes exact scene accuracy, joint accuracy across the three effect predictions, and task success on the same rollout cases used for the VLA. This baseline uses explicit scene supervision, candidate-action branches, and a rule-based command parser.

- `mini_physical_ai/models/wm_state.py` defines the scene representation and how to apply predicted effects.
- `mini_physical_ai/models/world_model.py` implements the perception and dynamics networks.
- `mini_physical_ai/datasets/wm.py` loads and deduplicates the supervised examples.
- `mini_physical_ai/models/planning.py` searches predicted states and chooses the next action.

## Train and evaluate the World Action Model

Generate the expert and World Model data before training. The WAM uses the same RGB and command encoder architecture as the VLA and learns from scratch. It predicts a three-step sequence of grid states and actions. Each step predicts tile contents, agent position, heading, and carried object. The action head uses those predicted distributions, and the recurrent decoder passes the predicted state and action to the next forecast step.

```bash
python -m mini_physical_ai train-wam --expert-dir data/expert --state-dir data/wm --output-dir runs/wam-new --device auto
python -m mini_physical_ai evaluate-wam --checkpoint runs/wam-new/best.pt --split test
```

The training loader builds windows from expert trajectories and masks steps beyond the end of each episode. State targets come from the simulator's observed outcome for each expert action. The training objective combines action cross-entropy with cross-entropy for the four state targets. The checkpoint with the highest validation rollout success is selected, with first-action accuracy as the tie-breaker.

During evaluation, WAM rolls out from the same initial states used for VLA and WM. It executes the first action from each forecast and forecasts again when the next RGB frame arrives. The report includes per-task success and forecast accuracy at each horizon, including accuracy specifically on tiles that changed from the starting frame.

- `mini_physical_ai/models/vision_language.py` contains the shared CNN, GRU, and FiLM encoder architecture.
- `mini_physical_ai/models/wam.py` implements the joint forecast and action decoder.
- `mini_physical_ai/datasets/wam.py` constructs episode-bounded training targets.
- `mini_physical_ai/training/forecast.py` computes the masked objective and horizon metrics.

## Evaluation results

The table reports successful test episodes and success rates for the saved `best.pt` checkpoints. Within each dataset, the three methods ran on the same held-out layouts. The 7.5k, 30k, and 100k datasets each have their own test split.

| Expert dataset | Task | VLA | WM + Planner | WAM |
| --- | --- | ---: | ---: | ---: |
| 7.5k | `Go to` | 8/34 (23.5%) | 34/34 (100%) | 5/34 (14.7%) |
| 7.5k | `Pick up` | 4/34 (11.8%) | 34/34 (100%) | 0/34 (0.0%) |
| 7.5k | `Move` | 0/34 (0.0%) | 34/34 (100%) | 0/34 (0.0%) |
| **7.5k** | **Overall** | **12/102 (11.8%)** | **102/102 (100%)** | **5/102 (4.9%)** |
| 30k | `Go to` | 41/136 (30.1%) | 136/136 (100%) | 59/136 (43.4%) |
| 30k | `Pick up` | 33/136 (24.3%) | 136/136 (100%) | 50/136 (36.8%) |
| 30k | `Move` | 11/136 (8.1%) | 136/136 (100%) | 18/136 (13.2%) |
| **30k** | **Overall** | **85/408 (20.8%)** | **408/408 (100%)** | **127/408 (31.1%)** |
| 100k | `Go to` | 239/458 (52.2%) | 458/458 (100%) | 401/458 (87.6%) |
| 100k | `Pick up` | 83/458 (18.1%) | 458/458 (100%) | 392/458 (85.6%) |
| 100k | `Move` | 74/458 (16.2%) | 458/458 (100%) | 326/458 (71.2%) |
| **100k** | **Overall** | **396/1,374 (28.8%)** | **1,374/1,374 (100%)** | **1,119/1,374 (81.4%)** |

VLA learns from expert action labels. WM also uses simulator state labels and all five candidate-action outcomes. Its planner interprets commands with the task templates. WAM uses state labels for the actions executed in the expert trajectories and learns a command-conditioned policy. These supervision and planning choices are part of the system comparison.

On the 7.5k test split, WAM's exact state forecast accuracy declined from 13.4% at step one to 1.2% at step three. Test timeouts accounted for 87 of 102 WAM episodes. On the 100k test split, the corresponding forecast accuracies were 59.5% and 29.0%, with 233 timeouts in 1,374 episodes.

### Test reports

- 7.5k dataset. [VLA](runs/vla/test.json) · [WM + Planner](runs/wm/test.json) · [WAM](runs/wam/test.json) · [Episode 644 GIF](runs/vla-wm-wam-episode-644.gif)
- 30k dataset. [VLA](runs/vla-30k/test.json) · [WM + Planner](runs/wm-30k/test.json) · [WAM](runs/wam-30k/test.json) · [Episode 263 GIF](runs/vla-wm-wam-30k-episode-263.gif)
- 100k dataset. [VLA](runs/vla-100k/test.json) · [WM + Planner](runs/wm-100k/test.json) · [WAM](runs/wam-100k/test.json) · [Episode 644 GIF](runs/vla-wm-wam-100k-episode-644.gif)

All three GIFs show the command `Move the blue box to the green area.` The 7.5k and 100k GIFs share test episode 644 and its initial layout. The 30k GIF shows the same command on test episode 263.
