import numpy as np
import random

grid_size = 5
Q = np.zeros((grid_size * grid_size, 4))
alpha = 0.1
gamma = 0.9
epsilon = 0.2


def state_to_index(x, y):
    return x * grid_size + y


def step(x, y, action):
    if action == 0:
        x = max(0, x - 1)
    elif action == 1:
        x = min(grid_size - 1, x + 1)
    elif action == 2:
        y = max(0, y - 1)
    elif action == 3:
        y = min(grid_size - 1, y + 1)
    if (x, y) == (grid_size - 1, grid_size - 1):
        return x, y, 10
    return x, y, -1


for episode in range(1000):
    x, y = 0, 0
    while (x, y) != (grid_size - 1, grid_size - 1):
        state = state_to_index(x, y)
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(Q[state])
        new_x, new_y, reward = step(x, y, action)
        new_state = state_to_index(new_x, new_y)
        Q[state, action] = Q[state, action] + alpha * (reward + gamma * np.max(Q[new_state]) - Q[state, action])
        x, y = new_x, new_y

x, y = 0, 0
path = [(x, y)]
while (x, y) != (grid_size - 1, grid_size - 1):
    state = state_to_index(x, y)
    action = np.argmax(Q[state])
    x, y, _ = step(x, y, action)
    path.append((x, y))

print("Đường đi tối ưu tìm được từ Q-Learning:", path)
