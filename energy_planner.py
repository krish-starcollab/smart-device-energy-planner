import itertools
import math

class Device:
    def __init__(self, name, priority, init_battery, charge_rate, drain_rate):
        self.name = name
        self.priority = priority # Higher number = higher priority
        self.battery = init_battery
        self.charge_rate = charge_rate
        self.drain_rate = drain_rate

class PlanningSystem:
    def __init__(self, devices, max_charge_slots, horizon, p_success=0.9, switch_penalty=5):
        self.devices = devices
        self.max_charge_slots = max_charge_slots
        self.horizon = horizon
        self.p_success = p_success
        self.switch_penalty = switch_penalty
        self.num_devices = len(devices)

    def get_possible_actions(self):
        """Generate all combinations of devices to charge up to max_charge_slots."""
        actions = []
        device_indices = list(range(self.num_devices))
        for i in range(self.max_charge_slots + 1):
            actions.extend(list(itertools.combinations(device_indices, i)))
        return actions

    def transition(self, state, action):
        """Apply charging and draining rules, ensuring values stay within 0-100."""
        new_state = list(state)
        for i, dev in enumerate(self.devices):
            if i in action:
                new_state[i] = min(100, new_state[i] + dev.charge_rate)
            else:
                new_state[i] = max(0, new_state[i] - dev.drain_rate)
        return tuple(new_state)

    def calculate_utility(self, plan_states, plan_actions):
        """Calculates the Expected Utility based on the specified formulas."""
        total_cost = 0
        total_reward = 0
        total_penalty = 0
        switching_actions = 0

        # Calculate switching actions
        for i in range(1, len(plan_actions)):
            if set(plan_actions[i]) != set(plan_actions[i-1]):
                switching_actions += 1

        for t in range(1, len(plan_states)):
            state = plan_states[t]
            # Battery Deficiency Cost at step t
            deficiency_cost = sum((100 - b) for b in state)
            total_cost += deficiency_cost
            
            # Rewards and Penalties based on priorities
            for i, b in enumerate(state):
                priority = self.devices[i].priority
                if b > 80:
                    total_reward += (10 * priority)
                elif b < 20:
                    total_penalty += (20 * priority)
                if b == 0:
                    total_penalty += 100 # Heavy depletion penalty

        total_cost += (switching_actions * self.switch_penalty)
        
        # Probabilities
        p_success_H = math.pow(self.p_success, self.horizon)
        p_failure_H = 1 - p_success_H

        # Expected Utility formula
        eu = (p_success_H * total_reward) - (p_failure_H * total_penalty) - total_cost
        return eu, total_cost

    def forward_search(self):
        """Explores all possible charging schedules over the planning horizon."""
        initial_state = tuple(d.battery for d in self.devices)
        actions = self.get_possible_actions()
        
        # Queue stores: (current_state, path_of_states, path_of_actions)
        queue = [(initial_state, [initial_state], [])]
        best_plan = None
        max_eu = float('-inf')
        all_plans_data = [] # To store data for visualization

        for step in range(self.horizon):
            next_queue = []
            for state, state_path, action_path in queue:
                for action in actions:
                    next_state = self.transition(state, action)
                    new_state_path = state_path + [next_state]
                    new_action_path = action_path + [action]
                    next_queue.append((next_state, new_state_path, new_action_path))
            queue = next_queue

        # Evaluate all generated plans at the horizon
        for _, state_path, action_path in queue:
            eu, cost = self.calculate_utility(state_path, action_path)
            all_plans_data.append({'states': state_path, 'actions': action_path, 'eu': eu})
            if eu > max_eu:
                max_eu = eu
                best_plan = {'states': state_path, 'actions': action_path, 'eu': eu, 'cost': cost}

        return best_plan, all_plans_data