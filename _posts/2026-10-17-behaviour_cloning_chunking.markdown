---
layout: post
title:  "Behaviour Cloning - Investigating Action Chunking"
date:   2026-10-16 15:35:13 +0530
categories: jekyll update
---

<figure style="text-align: center;">
  <img src="/figures/bc_actionchunking/denoising.gif"
       style="width:40%; display:block; margin:0 auto;">
  <figcaption style="margin-top:6px; font-size:0.85em; color:#666; text-align:center;">
    Denoising visualisation for Flow Matching policy
  </figcaption>
</figure>

# Introduction to Behaviour Cloning

# What is Action Chunking?

# Flow Matching

### Visualising Multimodality
<figure style="text-align: center;">
  <img src="/figures/bc_actionchunking/multimodal.png"
       style="width:50%; display:block; margin:0 auto;">
  <figcaption style="margin-top:6px; font-size:0.85em; color:#666; text-align:center;">
    Flow Matching Multi-Modality
  </figcaption>
</figure>

### Visualising Action Denoising operation
<figure style="text-align: center;">
  <img src="/figures/bc_actionchunking/denoising.gif"
       style="width:50%; display:block; margin:0 auto;">
  <figcaption style="margin-top:6px; font-size:0.85em; color:#666; text-align:center;">
    Denoising visualisation for Flow Matching policy
  </figcaption>
</figure>



# Experimental Setup
Environment, Data, policy types etc.
evaluation method, seeding
validation loss

### Does Action Chunking improve our policy?
To isolate the effects of action chunking, we trained a simple MSE action chunking policy that takes the current steps as input and outputs the next $k$ actions to take. We compare this with a vanilla Behvaiour Cloning (BC) policy that takes a single observation $o_t$ as input and outputs $a_t$. 

In the current setup, $k \in \lbrace 5,10,15\rbrace$ and we compare networks with 3 and 4 hidden layers respectively.

![chunking effect 3 layers](/figures/bc_actionchunking/chunking_effect_layers_3.png){: width="50%"}![chunking effect 4 layers](/figures/bc_actionchunking/chunking_effect_layers_4.png){: width="50%" }

Here, we can clearly see that for the same network size, and same number of train steps, action chunking has a materially significant effect on the performance of the policy. 

Higher chunk sizes performed better here with $k = 10, 15$ outperforming others.

### Does Flow Matching improve our policy?

In this section, we investigate whether the higher expressivity of flow matching, diffusion models help with performance on our environment.

Simply put, for $k \in \lbrace 5,10,15\rbrace$ we train both a MSE, Flow policy and compare their performance on the PushT environment side-by-side.

![flow matching effect 3 layers](/figures/bc_actionchunking/flow_policy_effect_layers_3.png){: width="49%" } ![flow matching effect 4 layers](/figures/bc_actionchunking/flow_policy_effect_layers_4.png){: width="49%" }

We see that flow matching sets a new benchmark with the highest returns becoming $> 0.8$ by the end of training. It also consistently outperformed MSE policies across chunk sizes.

We also see a slight shift in directionality of the chunk sizes, with a lower value of $k = 5$ outperforming all others.

### Changing up the Deployment Chunk Size
Here we make the distinction between the chunk size we trained on $k$ and the one on which we deployed $n$ where $n<k$. 

We compare how varying the values of $n$ influences the performance.

![Deployment Chunk Size 15](/figures/bc_actionchunking/deployment_chunk_size_15.png){: width="49%" } ![Deployment Chunk size 5](/figures/bc_actionchunking/deployment_chunk_size_5.png){: width="49%" }

We observe that for lower values of $n$, the policies perform noticeably worse. This makes sense since by deploying for low values of n, we forego one of the benefits of action chunking, i.e, horizon reduction. By increasing the frequence of prediction, we increase our horizon and increase the chance of compounding error.

As for the high values of $n$, for high chunk sizes $k=15$, we observe an optima after which performance seems to move towards degrading.

I assume this effect will be much more pronounced in more complicated environments with higher dimensional action spaces.

# Why does Action Chunking work?
I found the paper [Lazzati et al.](https://action-chunking.github.io/static/action_chunking.pdf) pretty interesting as they attempt to formulate experiments to test out the known hypotheses for why action chunking leads to performance improvement.

Concretely, they look at:
1. **Temporal Consistency** : By predicting action-chunks, the policy is better able to model temporally correlated behaviours which is natural in demonstration data.
2. **Horizon Reduction** : For only predicting once in $k$ timesteps, we are reducing the horizon of the environment, and reducing compunding error.
3. **Representation Learning** : Action chunking serves as an auxillary loss that improves the policy's internal representation learning

The paper outlines experiments that isolates and tests each of the above. In this blog I attempt to replicate some of them for my current use-case. Note : The paper presents results averaging across multiple tasks across Libero-90 and Robomimic. Our scope will be limited to the pushT environment only.

### Some terminology
In order to not get confused, let us familiarize ourselves the terminology that will help us with the experiments ahead. 

**Policy Notation**

For an action chunking policy trained for $k$ chunks and deployed for $n$, we denote it as : ${\hat\pi}_{k}^{n}$

For a policy that predicts current observation basis a delayed observation, i.e, $o_{t-d}$, denote it as : $\pi_{delay}^d$

We can use action chunking to act as a delayed policy by sampling from $\pi_{k}(. \mid o_{t-d})$ and taking the $(d+1)^{th}$ action. Denote this by $\pi_{delay}^{d}[{\hat\pi}_{k}]$. We can call this the *induced delayed policy*.

**Validation Error**

For a policy ${\hat{\pi}}_{k}$ ,we denote the validation error by $L_{val}({\hat\pi}_{k})$

. After splitting our trajectories into train and validation, the error is simply an average over all $k$ sized action chunks present in the trajectories, normalised by the chunk size $k$ and action dimension $d_{A}$.

### Experiment 1 - Temporal Consistency
The authors firstly claim that delayed policies are able to better model the demonstrations than single-step "Markovian" policies. To show this, they compare the Eval Rewards and $L_{val}$ for the policies ${\hat\pi}_k^1$ (Markov), <span>$\pi_{\text{delay}}^{d}\left[\hat{\pi}_{k}\right]$ </span> (delayed)and ${\hat\pi}_k^n$ (AC(n)) for $n>1$.

In a nutshell, the authors find that both delayed and AC(n) and delayed policies achieve lower validation loss than the Markov policy. They also find a higher success rate for both these policies. 

![Exp 1 Chunk Size 15](/figures/bc_actionchunking/exp1_chunk_size_15.png)

The above figure shows our replication of the same on PushT. In concordance with the paper, we do find that both the delayed and action chunked policies outperform the single step policy! This means that at the very least you are better off predicting using an older observation $o_{t-d}$ than $o_t$. This holds true across chunk sizes for both MSE & Flow matching policies (see appendix).

Where this result differs is somehow the polcies that perform better have a higher action prediction loss. Although the authors did note that $L_{val}$ is not a proxy for performance, I'm surprised that if delayed policy gets errors as high as 0.30, how can it continue to perform well? That or maybe there is some bug in my implementation that is escaping me.

### Experiment 2 - Representation Learning

To test representation learning, we ask a simple question. Which would perform better? A policy trained on $k=1$ and deployed for 1 (${\hat\pi}_1$), or a markov chunked policy trained for $k>1$ (${\hat\pi}_k^1$).

If we believe chunking to provide representational benefits, we should expect even a Markov Action Chunked policy to perform better than vanilla BC. 

![Exp 2 MSE](/figures/bc_actionchunking/exp2_mse.png)

In this figure we also put the corresponding delayed policies side-by-side (green bar). In the MSE case, for a given chunk size, we see that you're mostly worse off from a vanilla BC policy by predicting using the latest observation in a chunked policy. Rather the actual benefit you get is by predicting using a delayed observation. 

To make this concrete, the paper also trained an explicit delayed policy (not just the implicit one I've shown), and found that it performs very close to the implicit chunked policy. 

![Exp 2 Flow](/figures/bc_actionchunking/exp2_flow.png)

For the flow matching case, we do see marginal improvement over vanilla BC for $k=5$, predicting a single action using a past observation is still the better option.



### Appendix

![Deployment Chunk Size 10](/figures/bc_actionchunking/deployment_chunk_size_10.png){: width="40%"}




