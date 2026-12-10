---
layout: post
title:  "Setting up a robot learning system"
date:   2026-12-05 12:35:13 +0530
categories: jekyll update
---
#### Code available [here](https://github.com/yash-kj/maniskill-behaviour-cloning)

# 1. Introduction
For the past couple of months I've been investigating and conducting experiments on various RL, Behaviour cloning algorithms. The goal then was to look at simple environment tasks like LundarLander, HalfCheetah and simple manipulation tasks like gym PushT and develop the breadth of my algorithmic toolbox. 

Many things change however, as we move towards manipulating a 7-DoF robot arm in 3D space. Even before deployment, for the robot to learn in simulation we need to decide what the robot sees (full simulator state or camera images), how it's controlled (direct joint position, delta end-effector position etc.), how we evaluate its performance (beyond simple success%). Then there's all sorts of headaches with how do we get the data, ensure consistency in what we're training on and how we are evaluating, on what machine we replayed our robot trajectories on and . 

Getting all of these new variables to sink into your head can lead to information overload. For someone moving on from simpler RL environments to simulators used to train actual robots, it becomes important to prioritize what pieces of information are truly relevant to your learning goals. 

Hence, I aim this blog at someone who might have taken introductory courses, done some initial projects on robot learning and now wants to graduate to building an end-to-end learning system. 

# 2. Summary of Work & Scope 
I base my work on the [ManiSkill](https://maniskill.readthedocs.io/en/latest/index.html) framework, which is built upon the SAPIEN simulator. ManiSkill offers a diverse set of manipulation environments (PickCube, StackCube etc.) which can be vectorized and executed in a highly parallelised manner. It also has well documented benchmarks on ACT, Diffusion, PPO based policies. 

Concretely, the following is a summary of my work this month:
1. A dataset replay, training data creation pipeline module which does the following:
    - Downloads, replays and processes the demonstration trajectories into concatenated state data, image data arrays using PyTorch `Dataset` class. 
    - Provided intermediate checks for whether dataset download successful, whether trajectory replay successful, overwriting partially replayed trajectories.
    - Two dataset classes handline vanilla behaviour cloning along with flow-matching policy data.
2. Implementations of a) Vanilla Behaviour Cloning b) Flow Matching policies with freedom to choose a vision encoder from a simple 3 layer Conv network or ResNet-18 (pretrained or from scratch). Following observation modes are supported:
    - Robot proprioceptive state + priviliged state information - `obs_mode = "state_dict"`
    - RGB Camera images + Robot proprioceptive state - `obs_mode = "rgb"`
3. A holistic evaluation suite which moves beyond simple success% metrics, implemented for both un-batched, CPU batched and GPU batched evaluation modes. Currently written for `"PickCube-V1"`, `"PegInsertionSide-v1"` tasks. Uses priviliged simulator state information to bucket failures like :
    - Cube picked. But moved to incorrect location
    - Peg picked, insertion attempted, but unsuccessful
4. An `ObservationTransformer` class which serves as a store of the required observation schema. In order to facilitate the failure bucketing described above, the data is replayed in a single obs_mode, either `"rgb"` or `"state_dict"`, but the evaluation is done using `"state_dict+rgb"`(more discussion on why this was necessary later).
5. A special deployment wrapper for Flow Matching/Action Chunking policies which implements the `get_action` method. It stores action chunks given by our flow model and either a) returns latest action in the buffer if `action_horizon` steps haven't been executed yet b) Runs model on latest observation and stores the action chunk if buffer is unpopulated or we have finished executing the previous action horizon.
6. Experiments and discussion on training multi-modal policies.

# 3. Key Modules Deep Dive
### 3.1 Dataset Collection & Trajectory Replay
Maniskill already provides functions like `utils.download_demo` and `trajectory.replay_trajectory` to download and replay expert demonstration trajectories in whatever control_mode, obs_mode you choose. 

For a narrowly focussed project in which we'll be runnning and re-running training, debugging etc., it helps to only have to specify a limited set of essential arguments (`env_id`, `obs_mode`, `control_mode`,`demo_style`) and the data pipeline of downloading, replaying, processing being executed seamlessly.

Hence, in addition to implementing `download_demo` and `replay_demo` functions which just run the above ManiSkill methods from the CLI by feeding in args like `env_id`, I also incorporated simple checks like:

- If trajectory data has already been downloaded, don't download again.
- If existing dataset found with same obs_mode, control_mode parameters, don't run the expensive replay operation again. 
- If existing dataset found but found trajectory count < threshold * source trajectory count, either due to a prior failed replay run or a debugging run where replayed only a handful, re-run the replay.

Once we have a working demonstration-data 'fetcher', we can simply go ahead and create a torch `Dataset` class that can give us objects we can directly feed into training. 

ManiSkill already has starter code on their website on how to process trajectory.h5 files. They usually give observations in a nested-dictionary format which contain robot qpos, qvel, tcp_pose like values which differ from environment to environment.  

Hence I added in a few lines which do the following:
- For state based observations, do a tree search on the observation dictionary and concatenate the leaf nodes (which will be of type torch.Tensor or numpy.ndarray) together. 
- Note that we could've simply gotten a concatenated array had we set obs_mode = "state" instead of "state_dict". But due to what we're doing with the failure bucketing, it turns out it's useful to know exactly what values you are concatenating during training so that you can selectively sieve them out once you get a superset observation dictionary.
- For image based observations, fetch them from the sensor_data key and do normalization, channel permutation in the `__get_item__` method.

In order to extend the above to action chunked datasets.... WIP

Nothing too technical in this section. Just some convenience checks and some processing of the observation dictionary. However, we already see how things that'll be implemented way down the line during evaluation, influence the design of this step. 

### 3.2 Policies
A significant milestone I've been excited for is to finally train multi-modal policies using both state based and camera rgb data. A robot that can finally 'see'. 

My current policy borrows much from my previous implmentation of Behaviour cloning and flow matching, including the `compute_loss` and `sample_action` methods. To accomodate for vision based observation mode, I implemented a separate `_setup_vision` method that sets up the module's vision encoder.

We have the following options:
- `VisionEncoder` which simply stacks multiple ConvBlocks (Conv2d + BN + Relu) followed by a 1x1 conv layer, followed by Flatten(). 
- ResNet encoder which can operate under the following conditions-
    - PreTrained (yes/no)
        - If yes, freeze backbone weights or feed in a custom lr for backbone.
    - Use spatial softmax
        - Replace last avg pooling and fc layer a spatial softmax OR just replace final fc layer consistent with required embedding_dim.

The final policy head either takes in concatenated vision-encoded-embedding + robot-state-data or just full-state-data and feeds into a MLP network. 

### 3.3 Evaluation Suite
To have a way of evaluation that truly is useful, we need to look beyond what success rate can tell us. For many instances of training a policy, loss might be decreasing or even tending towards converging, SR% might be static, but the robot performance still might be steadily increasing. 

As an example, take the evaluation metrics implemented for PickCube:
```text
├── Cube Not Grasped
│   ├── TCP moved towards Cube
│   ├── TCP didn't move to Cube
├── Cube Grasped
|   ├── Cube moved towards Goal Pos
|   │   ├── Cube didn't slip
|   │   ├── Cube slipped
|   ├── Cube NOT moved towards Goal Pos
|   │   ├── Cube didn't slip
|   │   ├── Cube slipped
```
A training run might start off with the TCP learning to first move towards the cube but not grasping it. Slowly we might see instances of the cube being grasped. Only when the policy learns to accurately grasp and move the block to the right location will we see the first success pop up. 

In addition to being a useful tool for evaluation, this can also help us properly diagnose failure modes of a policy. If a particular seed is failing, we'll have an easier time correcting for it in terms of data collection.

I've implemented logic for two environments - `PickCube-v1`, `PegInsertionSide-v1`:

#### PickCube-v1
Observations used : `"is_grasped"`, `"obj_to_goal_pos"`, `"tcp_to_obj_pos"`
Full Logic:
```text
├── Cube Not Grasped - Total number of grasped timesteps<=3
│   ├── TCP moved towards Cube - TCP reduced its distance to cube by more than half at some point during the trajectory
│   ├── TCP didn't move to Cube
├── Cube Grasped - Total number of grasped timesteps>3
|   ├── Cube moved towards Goal Pos - Distance between cube and goal position reduced by more than half (from the initial) at some point in the trajectory
|   │   ├── Cube didn't slip
|   │   ├── Cube slipped - `"is_grasped"==False` at the final timestep 
|   ├── Cube NOT moved towards Goal Pos
|   │   ├── Cube didn't slip
|   │   ├── Cube slipped - `"is_grasped"==False` at the final timestep 
```

<div style="display: flex; gap: 15px;">

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/success_epoch89_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Success</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Cube Not Grasped _ TCP moved towards Cube_epoch0_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Cube Not Grasped | TCP moved towards Cube</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Cube Grasped _ Cube moved towards Goal Pos _ Cube Slipped_epoch89_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Cube Grasped | Cube moved towards Goal Pos | Cube Slipped</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Cube Not Grasped _ TCP didn't move to Cube_epoch0_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Cube Not Grasped | TCP didn't move to Cube</figcaption>
  </figure>

</div>



#### PegInsertionSide-v1
Observations used : `"peg_half_size"`, `"peg_pose"`, `"tcp_pose"`
Note that we don't have the very useful `"is_grasped"` observation for this environment. So we make do. 

Full Logic:
```text
├── Peg Not Picked - Peg Z-coordinate changed by less than 10% of its initial height
│   ├── TCP moved to Peg - Initial TCP-Peg distance reduced by more than half during the trajectory
│   ├── TCP Did NOT Move to Peg
├── Peg Picked - Peg Z-coordinate changed by more than 10% of its initial height
│   ├── Peg Moved To Hole - Initial Peg-Hole distance reduced by more than half during the trajectory
│   │   ├── Insertion Attempted - Peg-Hole distance <= 1.25xPeg-Half-Length at some point in the trajectory
│   │   │   ├── Peg Dropped - Peg final Z-coordinate within 10% of initial Z-coordinate
│   │   ├── Insertion Not Attempted
│   │   │   ├── Peg Dropped - Peg final Z-coordinate within 10% of initial Z-coordinate
│   ├── Peg Didn't Move To Hole
│   │   ├── Peg Dropped - Peg final Z-coordinate within 10% of initial Z-coordinate
```

<div style="display: flex; gap: 15px; margin: 25px 0;">

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Peg Not Picked | TCP Did NOT Move to Peg_epoch89_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Peg Not Picked | TCP Did NOT Move to Peg</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Peg Not Picked | TCP moved to Peg_epoch59_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Peg Not Picked | TCP moved to Peg</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Peg Picked | Peg Moved To Hole | Insertion Attempted | Peg Dropped_epoch59_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Peg Picked | Insertion Attempted | Peg Dropped</figcaption>
  </figure>

  <figure style="flex: 1; margin: 0; text-align: center;">
    <video width="100%" autoplay loop muted playsinline>
      <source src="/figures/mani_skill_figs/Peg Picked | Peg Moved To Hole | Insertion Attempted_epoch59_num0.mp4" type="video/mp4">
    </video>
    <figcaption>Peg Picked | Insertion Attempted</figcaption>
  </figure>

</div>

Note: For `"PegInsertionSide-v1"` I'm still tuning the thresholds for when we consider the peg to have been lifted, been moved close to the hole etc. Since many metrics are computed by us rather than given by the simulator, I saw a higher error rate of classification in this environment.

Batched eval : WIP

### 3.4 Additional Scaffolding
One common link between training and evaluation is the `ObservationTransformer` class that which helps in 'storing' the observation schema during training so that it can fetch the right observation keys when we get a superset dictionary.

For example, say we are training in `"rgb"` mode, the observations would look like this:
```text
Obs
├── agent
│   ├── qpos
│   ├── qvel
├── extra
|   ├── tcp_pose
|   ├── is_grapsed
├── sensor data
|   ├── camera 1 image
```

During evaluation, since we need simulator states no matter the training mode, we set observation mode in evaluation to `"state_dict + rgb"` which could look like:
```text
Obs
├── agent
│   ├── qpos
│   ├── qvel
├── extra
|   ├── tcp_pose
|   ├── tcp_to_obj_pose - Used for failure bucketing
|   ├── obj_to_goal_pose - Used for failure bucketing
|   ├── is_grapsed
├── sensor data
|   ├── camera 1 image
```

Thus, the class stores all dictionary paths used during training in a dfs-style fashion. Hence, when we move to evaluation, it can now traverse those same paths and only 'pick-out' the right keys from the master observation dict. 

The data is then processed similarly, states are concatenated, images are simply returned. 

In order to make action-chunking training exist in the same training-evaluation loop as normal BC policies, I implemented a simple `FlowMatchingDeploymentWrapper` which takes in the following arguments : `__init__(self,model,chunk_size,action_horizon,num_steps)`

It implements a `get_action` method that returns either a) If action buffer empty, run the observation through the model, populate the buffer, return the latest action b) If not empty, don't run the observation , return the latest action from the action buffer 

```python
@torch.no_grad()
def sample_action(self,observation : dict):
    if self.action_buffer is None or self.remaining_actions==0:
        sampled_actions = self.model.sample_actions(observation,num_steps=self.num_steps) 
        sampled_actions = sampled_actions[:,:self.action_horizon,:]
        self.action_buffer = sampled_actions
        self.remaining_actions = self.action_horizon

    return_idx = self.action_horizon-self.remaining_actions
    self.remaining_actions-=1

    return self.action_buffer[:,return_idx,:] 
```

# 4. Experimental Setup
For this project, I wanted to keep the experiments simple and more from the perspective of establishing baselines rather than investigate a narrow idea deeply as I did before (action chunking link here). 

Thus my experimental objectives are as follows:
- Illustrate how different control_modes influence ease, pace of learning by comparing `"joint_delta_pos"` and `"ee_delta_pos"`.
- Visualise evolution of trajectory buckets to show their utility over success%. 
- Get vision based multimodal policies working and compare among Vanilla-BC and Flow-matching. 
- Establish baseline performance for a much harder task like `"PegInsertionSide-v1"` and compare with established ManiSkill baselines. 

### 4.1 Comparing Control Modes

obs_mode = state_dict

![control mode comparison](/figures/mani_skill_figs/control_mode_comp.png)

We can clearly see that for identical hyperparameters, the model has a much harder time learning a good policy for joint_delta_pos. For vanilla-bc, ee_delta_pos control achieves a peak SR% of around 58%, whereas for joint_delta it struggles to make it past 10%.

A similar pattern can be seen for flow-matching where ee_delta_pos rapidly learns to get a 95%+ score with eventually solving the task completely. The joint_delta run plateaus ~50%. 

How we can think about this is end-effector control is usually made possible by inverse kinematics(IK). For a given dx, dy, dz in 3D space, IK can give you the changes in the robot joint activations needed to move in that direction. IK has special solvers and does not usually have a unique solution. joint_delta control mode in a way places the burden of learning the 'forward dynamics' of the robot on the neural network as well.

### 4.2 Training Multi-Modal Policies

I trained rgb based policies using the `VisionEncoder` class for encoding the observations with `num_conv_layers=3`. I had planned to do a comparison of training ResNets with different configurations (frozen backbone v/s custom backbone LR), but coldn't make time for it this month. We can see the results below:

![multi modal SR](/figures/mani_skill_figs/pickcube_sr_rgb.png){: width="80%" }

We see that for vanilla-bc the performance steadily rises and achieves a SR% of 60%+, which is **more** than its state based counterpart. We also do see the flow-matching policy learning, but not really even beating the vanilla-bc policy at any epoch. This was really surprising for me given how easily flow policies were thoroughly emerging as the best algorithms in my experiments. I do some more hypothesizing into this under-performance ahead. 

#### Failure Buckets Evolution

We see that the initial epochs demonstrated a high 'non-grasp-rate'. As training progressed, both of these metrics steadily decayed to small %ages.

![pickcube_not_grasp_tcp_moved](/figures/mani_skill_figs/pickcube_not_grasp_tcp_moved_2.png){: width="48%" }
![pickcube_not_grasp_not_move](/figures/mani_skill_figs/pickcube_not_grasp_not_move.png){: width="48%" }

One interesting thing is both the policies learn how to grasp the cube and the rest of the cases is just split between moving to the goal pos or not. We see flow-matching especially shows high numbers of episodes where it moved the object to the goal, but still ended up in a failure (likely due to truncation). It can be interesting to see how much these stats change by increasing the max_episode_timesteps value from 100 to say 150 during evaluation. 

![pickcube_grasp_moved_slipped](/figures/mani_skill_figs/pickcube_grasp_moved_slipped.png){: width="48%" }
![pickcube_grasp_moved](/figures/mani_skill_figs/pickcube_grasp_moved.png){: width="48%" }

We also visually see how the policy (especially vanilla-bc) demonstrated an early spike on being able to grasp the cube but NOT move it to the goal yet. As training progressed, this metric also gradually reduced.

![pickcube_grasp_not_moved](/figures/mani_skill_figs/pickcube_grasp_not_moved.png){: width="48%" }

Note that the y-axis values are not consistent among plots.


### 4.3 PegInsertion-v1 Performance & Flow-Matching Issues

I struggled to get good performance on the PegInsertion environment. I see a sub 5% performance in both flow-matching and vanilla-bc even for state based observations. The failure analysis shows that the robot does learn to move towards the peg and lift it. 

With training, we see that the episodes show substantial cases of the peg being moved to the hole and insertion being attempted. Most cases end up with either the peg falling or just truncations(See Appendix). 

While this could be in line with the baseline performance observed by ManiSkill as well for their BC policy, but the flow-matching policy really falls short of their established ACT, Diffusion Policy baselines:

| Policy |  Success Rate |
|--------|-------------:|
| Vanilla BC (M) | 0% |
| ACT (M) | 43% |
| DP (M) | 66% |
| Vanilla BC (O)| <2% |
| Flow Matching (O) | <5% |

<p style="text-align: center; font-size: 0.85em; color: gray;">
  PegInsertionSide-v1 Performance | M : Reported by ManiSkill | O : My Results
</p>

Given that flow matching policies usually do exhibit the same benefits of diffusion like multi-modal expressivity, the recurring under-performance of FM was surprising. Here is a list of hyperparameters comparing my implementation with ManiSkill.

| Hyperparameter | ManiSkill (DP) | Mine (FM) |
|---|---|---|
| Architecture | Conditional 1D U-Net | MLP (1024,1024)|
| Observation horizon | 2 | 1 |
| Action prediction horizon | 16 | 16 |
| Action execution horizon | 8 | 8 |
| Denoising / integration steps | 100 | 10-30 |
| Learning rate | 1e-4 | 1e-4 |
| Batch size | 1024 | 256 |
| Training gradient steps | 100,000 | 128,000 |
| Evaluation episode horizon | 300 | 300 |
| Control mode | pd_ee_delta_pose | pd_ee_delta_pose |

I had already tried keeping most hyper-parameters same for my runs, and although the baselines have some other differences like using LR warmup and AdamW instead of Adam, the architecture is where the implementations differ a lot and might warrant a deeper look. 

Just going by early reads and the limited literature survey I've done, ACT has explicit temporal modelling since it's based on the Transformer. Flow matching models in general don't, and hence the authors of the DP paper used a conditonal U-net that uses 1D temporal convolutions that have shared parameters across timesteps, as the architecture.

For my MLP if the past layer activations are 1024 dim, we would be multiplying this vector by a 1024 x chunk_size (assume action_dim=1) parameter matrix. Hence, for each timestep i (1<=i<=chunk_size), the output is the result of a completely different 1024 dim parameter vector. I believe such a situation would benefit a lot from shared parameters across timesteps.

I'll write another post about how things pan out in regards to the above. For now I'll actively be seeking out guidance with respect to my work. If anyone finds this relevant to their own research, do contact me :)


# References



# Appendix

### A1 PegInsertion Runs

![moved](/figures/mani_skill_figs/peg_insertion_figs/moved.png){: width="48%" }
![did_not_move](/figures/mani_skill_figs/peg_insertion_figs/did_not_move.png){: width="48%" }

At around epoch 419, all episodes are a split between insertion attempted + truncated (70) and insertion attempted + peg dropped (30) for flow-matching.

![ins_Attempted_dropped](/figures/mani_skill_figs/peg_insertion_figs/ins_Attempted_dropped.png){: width="48%" }
![ins_attempt](/figures/mani_skill_figs/peg_insertion_figs/ins_attempt.png){: width="48%" }





low chunk sizes perform better due to less required temporal modelling?






running multiple expts, limited scope
: `MSkillBCDataset` for vanilla behaviour cloning policies, `MSkillBCChunkedDataset` for action chunking policies.










