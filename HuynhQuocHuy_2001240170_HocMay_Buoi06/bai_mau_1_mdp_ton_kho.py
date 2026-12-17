import numpy as np

states = [0, 1, 2, 3, 4]
actions = [0, 1, 2, 3]
gamma = 0.9
demand_prob = [0.1, 0.2, 0.4, 0.2, 0.1]


def get_reward(s, a):
    cost_per_unit = 1
    holding_cost = 0.5
    selling_price = 2
    reward = -a * cost_per_unit - holding_cost * s
    for demand in range(len(demand_prob)):
        sold = min(s + a, demand)
        reward += demand_prob[demand] * (sold * selling_price)
    return reward


def transition(s, a):
    next_state_prob = np.zeros(len(states))
    for demand in range(len(demand_prob)):
        new_inventory = max(0, min(s + a - demand, max(states)))
        next_state_prob[new_inventory] += demand_prob[demand]
    return next_state_prob


def value_iteration(states, actions, gamma=0.9, theta=1e-4):
    V = np.zeros(len(states))
    policy = np.zeros(len(states), dtype=int)
    while True:
        delta = 0
        for s in states:
            v = V[s]
            action_values = []
            for a in actions:
                next_state_prob = transition(s, a)
                action_value = get_reward(s, a) + gamma * np.sum(next_state_prob * V)
                action_values.append(action_value)
            best_action_value = max(action_values)
            policy[s] = actions[np.argmax(action_values)]
            V[s] = best_action_value
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V, policy


V, policy = value_iteration(states, actions, gamma)

print("Giá trị tối ưu của từng trạng thái:")
for s in states:
    print(f"Trạng thái {s}: {V[s]:.2f}")

print("\nChính sách tối ưu:")
for s in states:
    print(f"Ở trạng thái {s}, đặt hàng {policy[s]} đơn vị.")
