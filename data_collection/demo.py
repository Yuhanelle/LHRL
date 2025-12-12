import sys
from pathlib import Path
from collections import deque
from typing import List, Tuple, Set, Optional
import random
import pickle
import os

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from expert_rl.expert_rl import GridWorld25v0


def manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def is_adjacent(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> bool:
    """Check if two positions are adjacent (Manhattan distance = 1)."""
    return manhattan_distance(pos1, pos2) == 1


def get_next_move(current: Tuple[int, int], target: Tuple[int, int], grid_size: int) -> Optional[int]:
    """
    Get the action to move from current position towards target.
    Returns: 0=noop, 1=up, 2=down, 3=left, 4=right, or None if already at target
    """
    dx = target[0] - current[0]
    dy = target[1] - current[1]
    
    # If already at target, return noop
    if dx == 0 and dy == 0:
        return 0
    
    # Prioritize horizontal movement if equal distance
    if abs(dx) >= abs(dy):
        if dx > 0:
            return 4  # right
        elif dx < 0:
            return 3  # left
        else:
            if dy > 0:
                return 2  # down
            else:
                return 1  # up
    else:
        if dy > 0:
            return 2  # down
        elif dy < 0:
            return 1  # up
        else:
            if dx > 0:
                return 4  # right
            else:
                return 3  # left


def find_shortest_path(start: Tuple[int, int], target: Tuple[int, int], 
                      obstacles: Set[Tuple[int, int]], grid_size: int) -> List[Tuple[int, int]]:
    """
    BFS to find shortest path from start to target, avoiding obstacles.
    Returns list of positions including start and target.
    """
    if start == target:
        return [start]
    
    queue = deque([(start, [start])])
    visited = {start}
    
    directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up, down, left, right
    
    while queue:
        current, path = queue.popleft()
        
        for dx, dy in directions:
            nx, ny = current[0] + dx, current[1] + dy
            
            # Check bounds
            if not (0 <= nx < grid_size and 0 <= ny < grid_size):
                continue
            
            next_pos = (nx, ny)
            
            # Check if it's the target
            if next_pos == target:
                return path + [next_pos]
            
            # Check if it's an obstacle or already visited
            if next_pos in obstacles or next_pos in visited:
                continue
            
            visited.add(next_pos)
            queue.append((next_pos, path + [next_pos]))
    
    # If no path found, return path to closest reachable position
    return [start]


def assign_agents_to_foods(agent_positions: List[Tuple[int, int]], 
                           food_positions: List[Tuple[int, int, int]],
                           grid_size: int) -> List[Optional[int]]:
    """
    Greedily assign agents to foods to minimize total distance.
    Uses a greedy approach: assign each agent to the closest unassigned food.
    Returns list of food indices for each agent (None if no assignment).
    """
    num_agents = len(agent_positions)
    num_foods = len(food_positions)
    
    # Create assignment list
    assignments = [None] * num_agents
    used_foods = set()
    
    # Create list of (agent_idx, food_idx, distance) tuples
    agent_food_distances = []
    for agent_idx in range(num_agents):
        for food_idx, (fx, fy, _) in enumerate(food_positions):
            distance = manhattan_distance(agent_positions[agent_idx], (fx, fy))
            agent_food_distances.append((agent_idx, food_idx, distance))
    
    # Sort by distance (closest first)
    agent_food_distances.sort(key=lambda x: x[2])
    
    # Assign greedily
    for agent_idx, food_idx, _ in agent_food_distances:
        if assignments[agent_idx] is None and food_idx not in used_foods:
            assignments[agent_idx] = food_idx
            used_foods.add(food_idx)
    
    return assignments


def plan_step_actions(agent_positions: List[Tuple[int, int]],
                      food_positions: List[Tuple[int, int, int]],
                      assignments: List[Optional[int]],
                      grid_size: int) -> List[int]:
    """
    Plan actions for all agents for one step, avoiding collisions.
    Returns list of actions for each agent.
    """
    num_agents = len(agent_positions)
    actions = [0] * num_agents  # Initialize with noop
    
    # First, determine desired next positions for each agent
    proposed_positions = []
    for agent_idx in range(num_agents):
        current_pos = agent_positions[agent_idx]
        food_idx = assignments[agent_idx]
        
        if food_idx is None:
            # No assignment, stay still
            proposed_positions.append(current_pos)
            continue
        
        fx, fy, _ = food_positions[food_idx]
        target = (fx, fy)
        
        # If agent is already on the food, stay still (food will be collected automatically)
        if current_pos == target:
            actions[agent_idx] = 0  # noop (food will be collected when step executes)
            proposed_positions.append(current_pos)
            continue
        
        # If agent is adjacent to food, use collect action
        if is_adjacent(current_pos, target):
            actions[agent_idx] = 5  # collect (will move to food)
            proposed_positions.append(target)
            continue
        
        # Otherwise, move towards food
        # Get next step in path
        obstacles = set(agent_positions)  # Avoid other agents
        path = find_shortest_path(current_pos, target, obstacles, grid_size)
        
        if len(path) > 1:
            next_pos = path[1]
            move_action = get_next_move(current_pos, next_pos, grid_size)
            if move_action is not None:
                actions[agent_idx] = move_action
                proposed_positions.append(next_pos)
            else:
                proposed_positions.append(current_pos)
        else:
            proposed_positions.append(current_pos)
    
    # Check for collisions and adjust
    blocked = set()
    
    # Rule 1: Check for swapping
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if (proposed_positions[i] == agent_positions[j] and 
                proposed_positions[j] == agent_positions[i]):
                blocked.add(i)
                blocked.add(j)
    
    # Rule 2: Check for same target cell
    cell_to_agents = {}
    for i, pos in enumerate(proposed_positions):
        cell_to_agents.setdefault(pos, []).append(i)
    
    for pos, agent_list in cell_to_agents.items():
        if len(agent_list) >= 2:
            for agent_idx in agent_list:
                blocked.add(agent_idx)
    
    # Update actions for blocked agents to noop
    for agent_idx in blocked:
        actions[agent_idx] = 0
    
    return actions


def collect_food_minimal_steps(env: GridWorld25v0, render: bool = True) -> int:
    """
    Collect all food with minimal steps while avoiding collisions.
    Returns the number of steps taken.
    """
    obs, info = env.reset()
    steps = 0
    
    if render:
        env.render()
    
    while True:
        # Get current state
        agent_positions = list(env.agent_positions)
        food_positions = list(env.food_positions)
        
        # Check if all food is collected
        if len(food_positions) == 0:
            break
        
        # Assign agents to foods
        assignments = assign_agents_to_foods(agent_positions, food_positions, env.grid_size)
        
        # Plan actions for this step
        actions = plan_step_actions(agent_positions, food_positions, assignments, env.grid_size)
        
        # Execute step
        obs, rewards, terminated, truncated, info = env.step(actions)
        steps += 1
        
        if render:
            env.render()
        
        if terminated or truncated:
            break
        
        # Safety check: prevent infinite loops
        if steps >= env.max_steps:
            break
    
    return steps


def collect_food_with_transitions(env: GridWorld25v0, render: bool = False) -> List[Tuple]:
    """
    Collect all food with minimal steps while recording all transitions.
    Returns a list of tuples: (current_state, action, reward, terminated, truncated, info, next_state)
    """
    transitions = []
    current_obs, info = env.reset()
    steps = 0
    
    if render:
        env.render()
    
    while True:
        # Get current state
        agent_positions = list(env.agent_positions)
        food_positions = list(env.food_positions)
        
        # Check if all food is collected
        if len(food_positions) == 0:
            break
        
        # Assign agents to foods
        assignments = assign_agents_to_foods(agent_positions, food_positions, env.grid_size)
        
        # Plan actions for this step
        actions = plan_step_actions(agent_positions, food_positions, assignments, env.grid_size)
        
        # Store current state before step
        current_state = current_obs.copy()
        
        # Execute step
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        
        # Record transition: (current_state, action, reward, terminated, truncated, info, next_state)
        transition = (
            current_state.copy(),
            actions.copy(),
            rewards.copy(),
            terminated,
            truncated,
            info.copy() if isinstance(info, dict) else info,
            next_obs.copy()
        )
        transitions.append(transition)
        
        # Update current state for next iteration
        current_obs = next_obs
        steps += 1
        
        if render:
            env.render()
        
        if terminated or truncated:
            break
        
        # Safety check: prevent infinite loops
        if steps >= env.max_steps:
            break
    
    return transitions


if __name__ == "__main__":
    # Collect transitions from 100 different environments
    num_environments = 400
    all_transitions = []
    
    print(f"Collecting transitions from {num_environments} different environments...")
    
    for env_idx in range(num_environments):
        # Randomize seed for each environment
        seed = random.randint(0, 1000000)
        
        # Create environment with random seed
        env = GridWorld25v0(mode="mode_1", seed=seed, render_mode=None)  # No rendering for speed
        
        # Collect transitions
        transitions = collect_food_with_transitions(env, render=False)
        all_transitions.extend(transitions)
        
        print(f"Environment {env_idx + 1}/{num_environments}: Collected {len(transitions)} transitions (seed={seed})")
        
        env.close()
    
    # Randomize all transitions
    random.shuffle(all_transitions)
    
    print(f"\nTotal transitions collected: {len(all_transitions)}")
    print(f"Sample transition structure:")
    if all_transitions:
        sample = all_transitions[0]
        print(f"  - Current state shape: {sample[0].shape}")
        print(f"  - Action type: {type(sample[1])}, length: {len(sample[1])}")
        print(f"  - Reward shape: {sample[2].shape}")
        print(f"  - Terminated: {sample[3]}")
        print(f"  - Truncated: {sample[4]}")
        print(f"  - Info: {sample[5]}")
        print(f"  - Next state shape: {sample[6].shape}")
    
    # Save transitions to file
    output_dir = PROJECT_ROOT / "data_collection" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "transitions.pkl"
    
    try:
        with open(output_file, 'wb') as f:
            pickle.dump(all_transitions, f)
        print(f"\n✓ Transitions saved to: {output_file}")
        print(f"  File size: {os.path.getsize(output_file) / (1024*1024):.2f} MB")
    except Exception as e:
        print(f"\n✗ Error saving transitions: {e}")
