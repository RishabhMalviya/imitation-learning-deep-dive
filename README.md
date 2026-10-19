# The Plan

Agents trained with imitation learning don't do well when run in closed-loop fashion in production environments. Often it is said that this is because of 'covariate shift', which is a term borrowed directly from non-RL ML literature.

What I'm trying to demonstrate with this project is why this is uniquely RL problem. The *source* of the covariate shift in RL isn't simply because of an inability of the environment to sufficiently represent states in production. The environments are often exactly the same as the ones the agents would encounter once deployed (take autonomous driving as an example).

The source of the covariate shift is because the states the agent encounters in production are determined by the agent's own actions (this is something unique to RL). The *trained agent's imperfections* cause the state distribution to be different in production, not the environment's imperfections.

Here's how I plan to demonstrate this:

## Environment Choice
I've chosen Metaworld's pick-place-v3 environment for this. It's a really simple environment (relatively quick to run) with a simple oracle algorithm provided out-of-the-box. The environment involved a gripper which has to pick up a puck and take it to a target location. The puck's initial position and the target position are sampled from within a box. These positions are both part of the states the agent sees. (Note: the gripper's initial position is always the same).

I also have ideas for interesting visualizations on this environment; these visualizations will help demonstrate the difference in behaviour of the oracle and IL-trained agents.

## Step 1 (Training env perfect, Evaluation env noisy)
Train an agent with simple Behavior Cloning. But add noise to the states when evaluating the agent (closed-loop evaluation). This validates the intuition that a simulation environment that is unable to represent the real-world will lead to a poor behavior in the real-world.

## Step 2 (Training env perfect, Evaluation env perfect)
Evaluate the agent trained in the previous step on an environment *without* noise. It should still perform badly. Investigate why this is the case:

These visualizations (scatter plots) should highlight the differences in the oracle and IL-trained agents' behaviours. They should explicitly show that the IL-trained agent runs into states that the oracle never encounters:
### 1. Gripper-Puck Distance at Various Gripper-Open Levels

### 2. Gripper Z-Location at Various Gripper-Open Levels

### 3. Gripper Z-location versus Gripper-Puck Distance

## Step 3 (Training env perfect, Evaluation env perfect, Noise added to training data)
Finally, we may try to make the training data more robust by adding noise to the training data. Again, the hope is that the agent's behavior during closed-loop evaluation doesn't reach a 100%, because simply adding noise to the training data states doesn't represent the *shift* in the distribution that is introduced during closed-loop evaluation (due to the uniquely RL problem of the agent's actions affecting it's future states). The states seen in the training data don't just have higher variance compared to the the states seen during closed-loop evaluation, they are biased w.r.t to it.
