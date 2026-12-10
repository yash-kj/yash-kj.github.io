---
layout: post
title:  "Building up the Policy Gradient"
date:   2026-09-18 15:35:13 +0530
categories: jekyll update
---

### Deriving Policy Gradient from the RL objective

The essential goal of Reinforcement Learning is to learn a policy parametrized by $\theta$ that maximises the following objective:

$$J(\theta) = E_{\tau \sim p_\theta(\tau)}[r(\tau)]$$

The Policy Gradient essentially aims to move $\theta$ in the direction of the above objective. The final approaches to approximate the above expectation using sampling multiple trajectories. 

In order for this approximation to still be a function of our parameters, we do the following trick:

$$J(\theta) = \int p_{\theta}(\tau)r(\tau)\,d\tau$$

$$ \nabla_{\theta} J(\theta) = \int \nabla_{\theta}\, p_{\theta}(\tau)r(\tau)\,d\tau$$

$$ \nabla_{\theta} J(\theta) = \int p_{\theta}(\tau) \nabla_{\theta}\log(p_{\theta})r(\tau)\, \,d\tau = \,E_{\tau \sim p_\theta(\tau)}[\nabla_{\theta}\log(p_{\theta}(\tau))r(\tau)]$$

We can also split up the log probability of the trajectory into a sum of individual state, action pairs.

Concretely,

$$ \nabla_{\theta} J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N}(\sum_{t=1}^{T} \nabla_{\theta}\log(\pi_{\theta}(a_{i,t}|s_{i,t})))(\sum_{t=1}^{T} r(s_{i,t},a_{i,t}))$$

Or alternatively, using the reward-to-go formulation, we get:

$$ \nabla_{\theta} J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N}(\sum_{t=1}^{T} \nabla_{\theta}\log(\pi_{\theta}(a_{i,t}|s_{i,t}))(\sum_{t'=t}^{T} r(s_{i,t'},a_{i,t'})))$$

This is something which can easily be optimised by gradient descent. This is basically the REINFORCE algorithm.

### Introducing a Baseline

One way of thinking about the above objective is that we are using a pure monte-carlo estimate of the Q-function $Q(s,a)$. 
Although this estimation is without bias, it can be pretty noisy (high variance) which can make optimisation difficult and time-taking, and hence, impractical.

One way of keeping zero bias but still reduce variance is to subtract a baseline from the Q estimate. This can be a static baseline (something like average of all rewards), or a state dependent baseline (in which case we learn a value network as well). 

In short, the reason it remains unbiased is it has no effect on the expectation : 

$$E_{\tau \sim p_\theta(\tau)}[\log(p_{\theta}(\tau))(r(\tau) - b)] = \int p_\theta(\tau)(r(\tau) - b)\,d\tau = E_{\tau \sim p_\theta(\tau)}[r(\tau)] - b\int p_{\theta}(\tau)\,d{\tau}$$

$$ = E_{\tau \sim p_\theta(\tau)}[r(\tau)] - b$$ 

The scalar $b$ vanishes when taking the gradient. We can see how introducing a state-dependent neural network baseline adds to the performance of our agent on our chosen environments.

![HalfCheetah Baseline](/figures/cheetah_baseline.png){: width="48%" } ![LunarLander Baseline](/figures/lander_baseline.png){: width="48%" }

A useful intuition when thinking of why high variance matters is suppose we had two training samples with associated rewards as +1 and -1. The neural network receives a very clean signal to increase the probability of one action and reduce the probability of the other.

Now suppose we just add constant factors that make them +8 and +10. Now, the neural network receiving positive reinforcement for both, would take a long time to end up in the same place as the previous case.

Thus, using a baseline, normalising the advantages etc. are all ways to 'centering' the Q values so that the optimization signal is clean.
### Generalising the Advantage Estimate

![HalfCheetah GAE](/figures/cheetah_gae.png){: width="48%" } ![LunarLander GAE](/figures/lander_gae.png){: width="48%" }

### Trust Region Methods

The algorithms we have seen till now work, but still have some issues.
1. Since the expectation is over the collected batch of samples, the algorithm is inherently on-policy, and each batch can only be used for **one** gradient update.
2. This is really sample inefficient and un-scalable when we would have huge batch sizes for complicated environments. 
3. To overcome this, we can take a step back and understand when and how we can use the same batch for **multiple** gradient updates.

In the next section, I will be discussing the build-up of the ideas that eventually led to things like Natural Policy Gradients, TRPO, PPO etc.

#### Policy Gradients as Policy Iteration
The policy iteration algorithm which roughly works as:
1. Evaluate advantages - $A^{\pi}_\theta(s,a)$
2. Set new policy using these advantages - $\pi' \leftarrow \pi$

This can be imagined as a much 'stronger' version of the policy gradient:
1. Evaluate advantages - $A^{\pi}_\theta(s_t,a_t)$ for current policy
2. Use $A^{\pi}_\theta(s_t,a_t)$ to get new policy $\pi'$

We will connect both of these in a bit, but first we will make the following claim:

$$J(\theta') - J(\theta) = E_{\tau \sim p_{\theta'}(\tau)}[\sum_t \gamma^t A^{\pi_{\theta}}(s_t,a_t)] - (1)$$

There are a couple of things to observe. a) The advantages are computed using the old policy $\theta$ whereas the trajectories have been collected using $\theta'$ (Hence, think of it as a version of Policy Iteration). b) If the above is true, maximising the quantity of the right wrt $\theta'$ will be the same as maximising the RL objective, i.e, J($\theta'$).

You can go through the proof in detail over here : [CS 285 - Lecture 9 (Slide 4)](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/deeprlcourse-fa23/static/slides/lec-9.pdf)

We can play around the RHS of equation 1 and write it as:

$$\sum_t E_{s_t \sim p_{\theta'}(s_t)}[E_{a_t \sim \pi_{\theta}(a_t | s_t)}[\frac{\pi_{\theta'}}{\pi_{\theta}}\gamma^t A^{\pi_\theta}(s_t,a_t)]] $$

We have basically expanded the expectation into states and action pairs, and done importance sampling on the action distribution. But note that the states are still being sampled from $p_{\theta'}$. If the states were being sampled from $p_{\theta}$, we would effectively be done, having shown that the Policy Gradient will **always** improve the RL objective no matter how old the policy used to estimate the advantages was. 

The next step in the analysis involves showing how 'off' we would be if we just did $s_t \sim p_{\theta}(s_t)$.

We effectively want to show that when policies are close together, i.e, $\lvert \pi_{\theta'}(a_t\mid s_t) - \pi_{\theta}(a_t\mid s_t) <= \epsilon \rvert$, the difference in expectations is bounded by a factor of $\epsilon$.

You can go through the proof in slides 8-12 of the lecture I've already linked. In the end, we get:

$$\sum_t E_{s_t \sim p_{\theta'}(s_t)}[E_{a_t \sim \pi_{\theta}(a_t | s_t)}[\frac{\pi_{\theta'}}{\pi_{\theta}}\gamma^t A^{\pi_\theta}(s_t,a_t)]] >= \sum_t E_{s_t \sim p_{\theta}(s_t)}[E_{a_t \sim \pi_{\theta}(a_t | s_t)}[\frac{\pi_{\theta'}}{\pi_{\theta}}\gamma^t A^{\pi_\theta}(s_t,a_t)]] - \sum 2\epsilon tC $$

#### Enforcing the constraint

The RHS is basically the Policy Gradient expression we've been looking for all this time. It basically implies we can keep maximising the RL objective as long as our new policy $\theta'$ is not too far from the initial $\theta$. 

We can alternatively use the KL as a bound on the policies as well. Concretely, this is what we get finally:

$$ \theta' \leftarrow argmax_{\theta'} \sum_t E_{s_t \sim p_{\theta}(s_t)}[E_{a_t \sim \pi_{\theta}(a_t | s_t)}[\frac{\pi_{\theta'}}{\pi_{\theta}}\gamma^t A^{\pi_\theta}(s_t,a_t)]] -(a)$$

$$D_{KL} (\pi_{\theta'}(a_t \mid s_t)\mid\mid\pi_{\theta}(a_t \mid s_t)) <= \epsilon -(b)$$

To actually enforce the constraint, we have a couple of options. 
1. Add in a KL penalty term to our loss function multiplied by a lagrange multiplier $\lambda$ which adapts to get bigger/smaller during the optimization process. 
2. Approximate the objectives **a** & **b** in and around $\theta$ using Taylor series, and write an update function that takes into account the optimal step size which will keep us in the KL bounds.

I won't go too much into detail, but I really love the 2nd option since it also re-interprets what gradient descent is and what it becomes after you introduce a constraint. This is also the approach used in algorithms like TRPO and Natural Gradients. Just for future reference, I want to summarise the approach in bullet points:

- If we want to bound the change, doesn't gradient descent already do that?
- Yes, but the bound it enforces is not in policy space but $\theta$ space. That is, $\mid\mid\theta' - \theta\mid\mid^2 <= \epsilon$
- However, small changes in $\theta$ can lead to big changes in $\pi_{\theta}$
- Fix : Use a 2nd order approximation of the KL term. 
- We essentially get a term which is a function of $\theta s$ and something called the *Fisher Information Matrix* 
- We can now use this matrix to calculate the required step size such that $\theta$ moves in the direction of the gradient of $J(\theta)$, but in a way that the KL constraint is enforced. 
- Side note: We use a 2nd order approx for the KL instead of a linear term since the slope of the KL near $\theta$ is zero.

#### PPO
PPO or "Proximal Policy Optimization" is an algorithm introduced in the same lineage of ideas discussed above. First introduced in 2017, it has become the benchmark for doing RL in many continuous control environments. Notable benefits include easy implementation and possibility of doing updates in mini-batches.

It aims to bound the policy updates by optimizing the clipped objective $L^{CLIP}$ objective:

$$L^{CPI}(\theta) = E_t[\frac{\pi_{\theta}(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}A_t] =  E_t[r_t(\theta)A_t]$$

$$L^{CLIP}(\theta) = E_t[min(r_t(\theta)A_t,clip(1-\epsilon,1+\epsilon,r_t(\theta))A_t)]$$

You can check out the paper [here](https://arxiv.org/pdf/1707.06347) for more intuition into how the clipping works and the results.

Below we can see results of an $\epsilon$-sweep for two simple gym environments "HalfCheetah-v5" & "LunarLander-v3".

![HalfCheetah PPO](/figures/cheetah_eps.png){: width="48%" } ![LunarLander PPO](/figures/lander_eps.png){: width="48%" }

Some Notes:
- For HalfCheetah, $\epsilon$ = 0.7 predictably gets an early spike in learning, but falters in later stages of training, probably due to aggressive policy updates. 
- I expected $\epsilon$ = 0.1 to give small but consistent increments in performance. While this holds for HalfCheetah, I did not expect it to perform so poorly in LunarLander.
- $\epsilon$ = 0.2 wins out as the best value of the parameter across both environments, and in line with the findings in the paper.
- *Note:*  The previous plots in this post did not have things like advantage normalization enabled to isolate the effects of advantage estimation. Over here we have enabled all things at our disposal like advantage normalization, truncation backup, GAE etc. 


#### A Deeper Look into Figure 2

While reading the paper, figure 2 really stood out as something giving us a mechanistic insight into what the algorithm is really doing. I thought I'd replicate the plot and write down my thoughts. 

What we are simply doing is interpolating the model between $\theta_{old}$ and $\theta_{new}$ and observing how the following metrics change:
- kl_div : KL Divergence between initial and interpolated policy -> $E_t[KL_t]$
- E_rtAt : The Importance Sampled Policy Gradient objective, $L^{CPI}$
- E_clipped_rt_at : $E_t[clip(1-\epsilon,1+\epsilon,r_t(\theta))A_t]$
- E_clipped_objective : The objective we are optimising, $L^{CLIP}$
- E_clipping_fraction : The %age of training samples getting "clipped" and hence, zero gradient. This wasn't in the original plot, but I thought it would be cool to see this visualised as well.

Note: ${\theta_{new}}$ corresponds to one policy update using PPO on HalfCheetah

![HalfCheetah figure 2](/figures/cheetah_figure2.png)

Some Notes:
- The paper says that $L^{CLIP}$ serves as a lower bound or "conservative" update compared to E_rtAt.
- As the KL increases, the $L^{CPI}$ keeps increasing while the green curve saturates. If we relied on $L^{CPI}$, we would keep getting big policy updates.
- The fact that $L^{CLIP}$ starts to decrease visually shows us that it has a negative gradient once the KL starts becoming too big. Thus, if during optimization it made a "bad" update, it would have the capacity to recover.
- This is essentially what allows us to safely perform multiple mini-batch updates on our collected samples.
- I haven't quite figured out why $L^{CLIP}$ starts to decrease with the interpolation factor. I would expect it to get saturated too. 


