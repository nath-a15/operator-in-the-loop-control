"""
Author: Nathaniel Assayag

Our online learner. OPRR(Override-as-Preference Reward Refinement) and Rule-based OPRR our proposed solution.

Every accept/override is treated as a preference decision between {suggested action, operator's intended action}.
We update the learned weight, using the same Boltzmann model as in acceptance.py.

Like in preferences.py, we also set w_i = exp(theta_i) in order to keep the weights positive.

The hard violation weight from the offline fit is much larger than the three other weights.
In gradient(), we see that dL/dtheta_i contains the factor w_i, this can lead to very different gradient magnitudes.
Hence, we use RMSprop instead of standard gradient descent to remove the dependency on w_i.

For each gradient step, we do not only use the most recent preference pair, we use all pairs collected so far and 
use forgetting on older pairs.

"""

import numpy as np
from scipy.special import expit

from core.acceptance import BIAS_TERM

LEARNING_RT = 0.1
FORGETTING = 0.99
RMS_DECAY = 0.95


class OPRR:

    def __init__(self, w0, learning_rt=LEARNING_RT, forgetting=FORGETTING, bias=BIAS_TERM, exclude_safety_rule_overrides=False):
        self.theta = np.log(w0.astype(float))
        self.learning_rt = learning_rt
        self.forgetting = forgetting
        self.bias = bias # assume bias is known not learned
        self.exclude_safety_rule_overrides = exclude_safety_rule_overrides # turned on for our proposed solution
        self.average_squared_gradient = np.zeros_like(self.theta) # used by RMSprop
        self.memory = [] # list of (cost_terms_sug, cost_terms_own, accepted)

    @property
    def cost_weights(self):
        return np.exp(self.theta)

    def gradient(self, cost_terms_sug, cost_terms_own, accepted):
        # gradient of the preference pair

        # y is 1 on accept, i.e. if sug is preferred, otherwise it is 0
        y = 1.0 if accepted else 0.0
        
        cost_weights = self.cost_weights
        cost_terms_difference = cost_terms_own - cost_terms_sug

        # Boltzmann: P(accept) = σ(β·(J_own − J_sug) + b)
        # Note that β is fixed and it is absorbed by the cost_weights
        J_own = np.dot(cost_weights, cost_terms_own)
        J_sug = np.dot(cost_weights, cost_terms_sug)
        # set z as the input of the sigmoid
        z = J_own - J_sug + self.bias
        
        # Our loss is L(θ)=−[ylogp+(1−y)log(1−p)]
        # Use the chain rule and dL_dθ = dL_dz * dz_dθ
        dL_dz = expit(z) - y
        dz_dtheta = cost_weights * cost_terms_difference 
        dL_dtheta = dL_dz * dz_dtheta
        return dL_dtheta

    def update(self, cost_terms_sug, cost_terms_own, accepted, safety_rule_override=False):
        # consume one pair, returns the current weights

        # Rule-based OPRR does not update the weights on safety overrides
        if self.exclude_safety_rule_overrides and safety_rule_override:
            return self.cost_weights

        self.memory.append((cost_terms_sug, cost_terms_own, accepted))

        # forgetting
        forgetting_weights = []
        n = len(self.memory)
        for i in range( n- 1, -1, -1):
            forgetting_weights.append(self.forgetting ** i)

        gradient_sum = np.zeros_like(self.theta) 
        for (sug, own, was_accepted), forgetting_weight in zip(self.memory, forgetting_weights):
            # recompute all gradients with the current cost_weights and multiply with forgetting weight
            gradient_sum += forgetting_weight * self.gradient(sug, own, was_accepted) 
        average_gradient = gradient_sum / sum(forgetting_weights)

        # RMSprop
        # first we update the average squared gradient
        self.average_squared_gradient = RMS_DECAY * self.average_squared_gradient + (1 - RMS_DECAY) * average_gradient**2
        # Then, we use it the sqrt of the average squared gradient to scale our gradient updates
        epsilon = 1e-8 # to avoid dividing by 0
        self.theta -= self.learning_rt * average_gradient / (np.sqrt(self.average_squared_gradient) + epsilon) 
        return self.cost_weights
