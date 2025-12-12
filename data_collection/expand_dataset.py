import sys
from pathlib import Path
from typing import List, Tuple
import pickle
import numpy as np
import copy

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from expert_rl.expert_rl import GridWorld25v0


def restore_env_state(env: GridWorld25v0, agent_positions, agent_levels, food_positions, t):
    """Restore environment to a specific state."""
    env.agent_positions = copy.deepcopy(agent_positions)
    env.agent_levels = copy.deepcopy(agent_levels)
    env.food_positions = copy.deepcopy(food_positions)
    env.t = t
    # Reset agent paths (not critical for stepping, but good practice)
    env.agent_paths = [[] for _ in range(env.num_agents)]


def extract_state_from_obs(obs: np.ndarray):
    """
    Extract environment state from observations.
    obs shape: (num_agents, 18) - observations for all agents
    
    Observation format per agent: [sx, sy, sL, nx, ny, nL, f1x, f1y, f1L, f2x, f2y, f2L, f3x, f3y, f3L, f4x, f4y, f4L]
    """
    num_agents = obs.shape[0]
    agent_positions = []
    agent_levels = []
    
    # Extract agent positions and levels from each agent's self observation
    for i in range(num_agents):
        sx, sy, sL = int(obs[i, 0]), int(obs[i, 1]), int(obs[i, 2])
        agent_positions.append((sx, sy))
        agent_levels.append(sL)
    
    # Extract food positions by combining all agents' observations
    # Each agent sees 3 out of 4 foods, so combining all should give us all foods
    # Observation format: [sx, sy, sL, nx, ny, nL, f1x, f1y, f1L, f2x, f2y, f2L, f3x, f3y, f3L, f4x, f4y, f4L]
    food_positions_set = set()
    
    # Food visibility mapping (from gridworld25_env.py):
    # Agent 0 sees foods 0,1,2 (slots 0,1,2)
    # Agent 1 sees foods 1,2,3 (slots 0,1,2)
    # Agent 2 sees foods 2,3,0 (slots 0,1,2)
    # Agent 3 sees foods 3,0,1 (slots 0,1,2)
    # Slot 3 (f4) is always zeroed (hidden)
    
    for agent_idx in range(num_agents):
        # Check first 3 food slots (each agent sees 3 foods)
        for food_slot in range(3):
            fx = int(obs[agent_idx, 6 + food_slot * 3])
            fy = int(obs[agent_idx, 7 + food_slot * 3])
            fL = int(obs[agent_idx, 8 + food_slot * 3])
            # Food level should be 1 (non-zero), and position should be valid
            # Note: position (0,0) is valid, so we check fL > 0
            if fL > 0:
                food_positions_set.add((fx, fy, fL))
    
    food_positions = list(food_positions_set)
    
    return agent_positions, agent_levels, food_positions


def expand_transitions_with_env(transitions: List[Tuple]) -> List[dict]:
    """
    Expand dataset by actually stepping the environment with alternative actions.
    For each transition, for each agent, try all other actions and compute the actual next_state.
    
    Returns:
        List of dictionaries, each containing:
        - 'original': the original transition tuple
        - 'expanded': list of expanded transition tuples
    """
    expanded_data = []
    
    print(f"Expanding {len(transitions)} transitions with environment simulation...")
    
    num_agents = 4
    num_actions = 6
    
    # Create a temporary environment for stepping
    temp_env = GridWorld25v0(mode="mode_1", seed=0, render_mode=None)
    
    for idx, transition in enumerate(transitions):
        if (idx + 1) % 100 == 0:
            print(f"  Processing transition {idx + 1}/{len(transitions)}...")
        
        current_state, original_actions, original_reward, original_terminated, original_truncated, original_info, original_next_state = transition
        
        # Store the original transition (make copies to avoid reference issues)
        original_transition = (
            current_state.copy(),
            original_actions.copy(),
            original_reward.copy(),
            original_terminated,
            original_truncated,
            original_info.copy() if isinstance(original_info, dict) else original_info,
            original_next_state.copy()
        )
        
        expanded_for_this = []
        
        # Extract environment state from current_state observation
        try:
            agent_positions, agent_levels, food_positions = extract_state_from_obs(current_state)
            
            # Restore environment to this state
            restore_env_state(temp_env, agent_positions, agent_levels, food_positions, 0)
            
            # For each agent, try all alternative actions
            for agent_idx in range(num_agents):
                original_action = original_actions[agent_idx]
                
                for alternative_action in range(num_actions):
                    if alternative_action == original_action:
                        continue
                    
                    # Create new action list with this agent's action changed
                    new_actions = list(original_actions)
                    new_actions[agent_idx] = alternative_action
                    
                    # Restore state again before stepping (in case previous step modified it)
                    restore_env_state(temp_env, agent_positions, agent_levels, food_positions, 0)
                    
                    # Step with new actions
                    new_next_state, new_reward, new_terminated, new_truncated, new_info = temp_env.step(new_actions)
                    
                    # Create new transition with actual computed values
                    new_transition = (
                        current_state.copy(),
                        new_actions.copy(),
                        new_reward.copy(),
                        new_terminated,
                        new_truncated,
                        new_info.copy() if isinstance(new_info, dict) else new_info,
                        new_next_state.copy()
                    )
                    
                    expanded_for_this.append(new_transition)
        
        except Exception as e:
            # If state extraction fails, skip this transition
            print(f"    Warning: Failed to process transition {idx + 1}: {e}")
            continue
        
        # Store the original and its expanded transitions
        expanded_data.append({
            'original': original_transition,
            'expanded': expanded_for_this
        })
    
    temp_env.close()
    return expanded_data


if __name__ == "__main__":
    # Load transitions from pkl file
    input_file = PROJECT_ROOT / "data_collection" / "data" / "transitions.pkl"
    
    if not input_file.exists():
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)
    
    print(f"Loading transitions from: {input_file}")
    with open(input_file, 'rb') as f:
        transitions = pickle.load(f)
    
    print(f"Loaded {len(transitions)} transitions")
    
    # Expand the dataset
    # For each transition, for each agent, create new transitions with alternative actions
    expanded_data = expand_transitions_with_env(transitions)
    
    # Calculate statistics
    total_expanded = sum(len(item['expanded']) for item in expanded_data)
    print(f"\nExpanded to {total_expanded} transitions from {len(expanded_data)} originals")
    if len(expanded_data) > 0:
        avg_expansions = total_expanded / len(expanded_data)
        print(f"Average expansions per original: {avg_expansions:.2f}")
    
    # Save expanded dataset
    output_dir = PROJECT_ROOT / "data_collection" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "transitions_expanded.pkl"
    
    try:
        with open(output_file, 'wb') as f:
            pickle.dump(expanded_data, f)
        print(f"\n✓ Expanded transitions saved to: {output_file}")
        print(f"  File size: {output_file.stat().st_size / (1024*1024):.2f} MB")
    except Exception as e:
        print(f"\n✗ Error saving expanded transitions: {e}")
        raise
    
    # Print sample
    if expanded_data:
        print(f"\nSample data structure:")
        sample = expanded_data[0]
        print(f"  - Original transition:")
        orig = sample['original']
        print(f"    - Current state shape: {orig[0].shape}")
        print(f"    - Action: {orig[1]}")
        print(f"    - Reward shape: {orig[2].shape}")
        print(f"  - Number of expanded transitions: {len(sample['expanded'])}")
        if sample['expanded']:
            exp = sample['expanded'][0]
            print(f"  - Sample expanded transition:")
            print(f"    - Current state shape: {exp[0].shape}")
            print(f"    - Action: {exp[1]}")
            print(f"    - Reward shape: {exp[2].shape}")
    
    print(f"\nUsage example:")
    print(f"  with open('{output_file}', 'rb') as f:")
    print(f"      data = pickle.load(f)")
    print(f"  # Access original and expanded transitions:")
    print(f"  for item in data:")
    print(f"      original = item['original']")
    print(f"      expanded = item['expanded']")

