# Tensorflow was warning about oneDNN optimization and floating-point reordering
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


import numpy as np
import tensorflow as tf
import argparse
from tensorflow.keras import layers
from Card import Card, Suit, Rank
from tqdm import tqdm

# Import pettingZoo env that wraps HeartsEngine
from hearts_env import env 

# Global Variables
# Observation length = 1 (Play/Pass) + 1 (hearts broken) + 4 (trick suit, 1 of 4 possible)
# + 1 (first trick flag) + 52 (cards in hand) + 52 (cards played in current trick) + 4 (normalized round scores) = 115
# Temporal Additions: + 52 (previously played cards) + 4 (seat position, 1-hot) + 1 (trick number, normalized) = 57
# Independent experimental extensions (NOT cumulative):
# M0: 115; M1: 172; M2a: 380 = M1 + 4*52; M2b: 184 = M1 + 3*4.
# Model dimensions must always match the PettingZoo observation-space size.
# Select the active model in model_config.py (with alternatives commented there).
from model_config import MODEL_VARIANT, OBS_DIM, SAVE_PATH_POLICY, SAVE_PATH_VALUE
NUM_CARDS = 52          # Number of cards possible in deck, also number of output neurons
GAMMA = 0.99            # Discount factor - Hyperparameter, may change
BATCH_SIZE = 5          # Implement learning in batches instead of per-hand

# Reproducability seeds
BASE_SEED = 814
EVAL_SEED = 1000000

tf.keras.utils.set_random_seed(BASE_SEED)
tf.config.experimental.enable_op_determinism()

# For training a single agent against other trained agents, we choose player 1 (or player_0 in the env)
LEARNING_AGENT = None
# We will also add the ability for a human to play as well
HUMAN_AGENT = "player_2"
# For validation we'll use our trained agent against random agents
VAL_AGENT = "player_0"

# Saving/loading the selected model uses variant-specific names from
# model_config.py. IMPORTANT: these names are for NEW training runs; original
# weights must be located and matched to their historical observation variant.

# No longer necessary after removing illegal moves before softmax
# ZERO_POLICY_MASS_COUNT = 0

# Weights for M0 are frozen here:
FROZEN_POLICY_WEIGHTS = "frozen_m0_policy.weights.h5"
FROZEN_VALUE_WEIGHTS = "frozen_m0_value.weights.h5"

# Policy model is shared by all 4 players, so must be global
# Sequential model, with 3 hidden layers
# 256 was found to be a good amount of neurons
# Relu used for ease of calcuations
# Softmax used due to many potential plays returned
policy_model = tf.keras.Sequential([
    layers.Input(shape=(OBS_DIM,)),                    # observation vector
    layers.Dense(256, activation="relu"),              # hidden layer 1
    layers.Dense(256, activation="relu"),              # hidden layer 2
    layers.Dense(256, activation="relu"),              # hidden layer 3
    # layers.Dense(NUM_CARDS, activation="softmax"),     # π(a|s) Modification to make action masking stable and consistent between sampling and training
    layers.Dense(NUM_CARDS, activation=None)            # Use raw card scores
    ])
        
# Optimizer = Nadam (Hyperparameter) with learning_rate 0.0001 (Hyperparameter)
optimizer = tf.keras.optimizers.Nadam(learning_rate=0.0001)

# Actor-Critic Framework (REINFORCE not working by itself)
# Almost same setup as policy model, but only 1 output
value_model = tf.keras.Sequential([
    layers.Input(shape=(OBS_DIM,)),                    # observation vector
    layers.Dense(256, activation="relu"),              # hidden layer 1
    layers.Dense(256, activation="relu"),              # hidden layer 2
    layers.Dense(256, activation="relu"),              # hidden layer 3
    layers.Dense(1, activation=None),                    
])

# Weight for value loss in total loss
VALUE_LOSS_COEFF = 0.5  

# Help to visualize cards for human player:
def index_to_card_string(card_index: int) -> str:
    suit_id = card_index // 13
    rank_id = (card_index % 13) + 2

    card = Card(rank_id, suit_id)
    return str(card)

# Determines human player's current seat
def get_human_index(hearts_env):
    return hearts_env.agentPlayerIndex(HUMAN_AGENT)

# Help to visualize human player's hand
def print_full_hand(hearts_env, human_index: int):
    hand_mask = hearts_env.game.players[human_index].hand.hand
    cards = [index_to_card_string(i) for i, v in enumerate(hand_mask) if v == 1]

    print("\nYour full hand:")
    if cards:
        def suit_key(card_str: str):
            return card_str[-1]  # 'c','d','s','h'
        cards_sorted = sorted(cards, key=suit_key)
        print("  " + " ".join(cards_sorted))
    else:
        print("  (empty)")

# Help to let human player know what phase the game is in
def print_pass_phase_state(hearts_env, human_index: int, human_passed_cards: list[int]):
    print("\n=== PASS PHASE ===")
    print_full_hand(hearts_env, human_index)

    if human_passed_cards:
        print("\nCards you have selected to pass so far:")
        for idx in human_passed_cards:
            print(f"  {index_to_card_string(idx)} (index {idx})")
    else:
        print("\nYou have not selected any cards to pass yet.")       

# Help to let human player know what cards were passed to them
def print_pass_results(hearts_env, human_index: int):
    received = hearts_env.game.passingCards[human_index]  # list of Card objects
    if not received:
        print("\nYou did not receive any cards from passing this round (no-pass round or bug).")
        return 
    
    print("\n=== PASS RESULTS ===")
    print("You received the following cards from the pass:")
    for card in received:
        print(f"  {index_to_card_string(card)}")  # Card.__str__() already prints like 'Qd', 'As'

# Helper to visualize to humans the current trick state
def print_current_trick_state(hearts_env):
    """Show the active trick in clockwise play order."""
    trick = hearts_env.game.currentTrick

    print(f"\n--- Trick {hearts_env.game.trickNum + 1} ---")

    if trick.cardsInTrick == 0:
        print("No cards have been played in this trick yet.")
        return

    # agent_selection identifies the next player to act.
    next_player = hearts_env.agentPlayerIndex(
        hearts_env.agent_selection
    )
    player_count = len(hearts_env.possible_agents)
    leader = (next_player - trick.cardsInTrick) % player_count

    print(f"Cards played so far ({trick.cardsInTrick}/4):")

    for offset in range(trick.cardsInTrick):
        player_index = (leader + offset) % player_count
        card = trick.trick[player_index]
        name = hearts_env.game.players[player_index].name
        print(f"  {offset + 1}: {name}: {index_to_card_string(card)}")

# Define random policy for validation testing
def random_policy(obs: dict, rng=None) -> int:
    # Initialize action mask
    action_mask = np.array(obs["action_mask"], dtype=np.float32)

    # Only need to mark the indices where cards are legal
    legal_indices = np.where(action_mask == 1)[0]

    # Debugging: If no legal actions, return none (shouldn't be possible)
    if len(legal_indices) == 0:
        return None

    if rng is None:
        return int(np.random.choice(legal_indices))
    
    # Otherwise, return random legal card
    return int(rng.choice(legal_indices))

# Define human policy to take human input
def human_policy(obs: dict) -> int:
    # Initialize action mask
    action_mask = np.array(obs["action_mask"], dtype=np.int8)

    # Ran into problems if the action mask was scalar, so have to convert if it is
    if action_mask.ndim == 0:
        print("Warning, action mask is scalar")
        action_mask = np.full(NUM_CARDS, action_mask, dtype=np.int8)

    # Only need to mark the indices where cards are legal - Implement for rest of hands?
    legal_indices = np.where(action_mask == 1)[0]

    # Debugging: If no legal actions, return none (Should not be possible)
    if len(legal_indices) == 0:
        print("No legal actions, returning None")
        return None

    # Print cards legal to play in current trick
    print("Legal cards:")
    for i, index in enumerate(legal_indices):
        print(f"    [{i}] {index_to_card_string(index)} (index {index})")

    # Have player choose a card by hand index number, making sure the choice is legal
    while True:
        try:
            choice_str = input(f"Select a card by number [0..{len(legal_indices) - 1}]: ")
            choice = int(choice_str)
            if 0 <= choice < len(legal_indices):
                chosen_action = int(legal_indices[choice])
                print(f"You played: {index_to_card_string(chosen_action)} (index {chosen_action})")
                return chosen_action
            else:
                print("Invalid choice number, try again: ")

        except ValueError:
            print("Please enter an interger")

# Function to determine action based on policy and action mask
def modelPolicy(obs_vector, action_mask, rng=None):
    # # Have to add batch dimension for Keras, caused problems otherwise
    # obs_batch = np.expand_dims(obs_vector, axis=0) # Upgrade below
    obs_batch = np.asarray(obs_vector, dtype=np.float32)[None, :]

    # # Create array of size 52 to hold model's output softmax probabilities of playing each card
    # probabilities = policy_model(obs_batch, training=False).numpy()[0]

    # # Determine which actions are actually legal. Upgraded below
    # legal_indices = np.where(action_mask == 1)[0]
    legal_mask = np.asarray(action_mask) == 1
    if not np.any(legal_mask):
        raise RuntimeError("Environment returned no legal actions.")

    logits = policy_model(obs_batch, training=False)[0]

    # We apply softmax after setting illegal cards to zero so there is no chance they can be played
    masked_logits = tf.where(legal_mask, logits, tf.cast(-np.inf, logits.dtype))
    probabilities = tf.nn.softmax(masked_logits, axis=-1).numpy()
    probabilities = probabilities.astype(np.float64)

    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError("Policy produced invalid action probabilities.")

    # Correct small rounding differences for sampler.
    probabilities /= probabilities.sum()

    # Old probability calculations -- No longer needed
    # # We have to mask out illegal actions, in action_mask illegal actions are 0 and legal actions are 1 so we can multiply to get rid of them
    # masked_probabilities = probabilities * action_mask

    # # We need to renormalize probabilities after removing illegal actions, so we find the sum of the remaining probabilities
    # total = masked_probabilities.sum()

    # # Numerical/policy-collapse safeguard:
    # # the environment has legal moves, but the policy placed zero
    # # usable probability mass on all of them.
    # if not np.isfinite(total) or total <= 0:
    #     print(
    #         "WARNING: policy assigned zero/invalid "
    #         "probability mass to all legal actions; "
    #         "choosing uniformly among legal actions."
    #     )

    #     global ZERO_POLICY_MASS_COUNT
    #     ZERO_POLICY_MASS_COUNT += 1
    #     print(
    #         f"WARNING: zero legal policy mass "
    #         f"(occurrence #{ZERO_POLICY_MASS_COUNT})"
    #     )

    #     if rng is None:
    #         return int(np.random.choice(legal_indices))

    #     return int(rng.choice(legal_indices))

    # # We have to put a check for non legal moves for debugging purposes:
    # # If no legal moves:
    # if total == 0:
    #     print("  WARNING: no legal actions available, passing None")
    #     return None

    # # We then divide the probabilities by the total to find the new probability percentages
    # masked_probabilities /= total

    # if rng is None:
    #     # Return a random card choice from the present probabilities -- this is the experimentation of the model
    #     action = np.random.choice(NUM_CARDS, p=masked_probabilities)
    # else:
    #     action = rng.choice(NUM_CARDS, p=masked_probabilities)

    # # Return the card choice - cast to int to make sure it will work with the array
    # return int(action)

    if rng is None:
        chooser = np.random
    else:
        chooser = rng
    chooser = np.random if rng is None else rng
    return int(chooser.choice(NUM_CARDS, p=probabilities))





# We have to discount rewards as earlier plays are more important than later plays
def discount_rewards(rewards, gamma=GAMMA):
    # Rewards have to be set to float for the math we will do to discount
    rewards = np.array(rewards, dtype=np.float32)
    discounted_rewards = np.zeros_like(rewards, dtype=np.float32)

    # Initialize total variable
    total = 0.0

    # Going backwards, add to our rewards the gamma * currentTotal so future rewards are discounted
    for index in reversed(range(len(rewards))):
        total = rewards[index] + gamma * total
        discounted_rewards[index] = total

    # Return the discounted rewards
    return discounted_rewards

# Function to play single hand/round of Hearts
def play_hand(hearts_env, seed=None):
    global LEARNING_AGENT
    # Set Trajectories as variable that holds all important lists:
    # Note: Updated so each agent learns from play, not just seat 0
    trajectories = {agent: {"obs": [], "actions": [], "action_masks": [], "rewards": []} for agent in hearts_env.possible_agents}

    # Reset the environment for the new round
    hearts_env.reset(seed=seed)

    # We have to track rewards from last action taken by each player for that specific environment
    # Initialize that saved information here
    last_obs = {agent: None for agent in hearts_env.possible_agents}
    last_action = {agent: None for agent in hearts_env.possible_agents}
    last_action_mask = {agent: None for agent in hearts_env.possible_agents}

    # PettingZoo will loop over all agents in turn order until the hand is over
    for agent in hearts_env.agent_iter():
            # Get environmental data from agent whose turn it is
            obs, reward, terminated, truncated, info = hearts_env.last()

            # Print basic debug info
            # print(f"Step {step_count:3d} | Agent: {agent:8s} | "
            #     f"Reward: {reward:5.2f} | Terminated: {terminated} | Truncated: {truncated}")

            # We want to save the reward for the agent's previous action
            # This is applied later due to possibility of trick not having ended yet
            # If there is a previous action/environment:
            if last_obs[agent] is not None and last_action[agent] is not None and last_action_mask[agent] is not None:
                trajectories[agent]["obs"].append(last_obs[agent])
                trajectories[agent]["actions"].append(last_action[agent])
                trajectories[agent]["action_masks"].append(last_action_mask[agent])
                trajectories[agent]["rewards"].append(float(reward))


            # If this agent is done for this hand then it takes no action
            if terminated or truncated:
                last_obs[agent] = None
                last_action[agent] = None
                last_action_mask[agent] = None

                hearts_env.step(None)
                continue

            # Get observations
            obs_vector = obs["observation"]
            # Get action mask
            action_mask = obs["action_mask"]

            # Call the model and get the policy choice:
            action = modelPolicy(obs_vector, action_mask)

            # Save the  agent's observations and action to the last turn variables
            last_obs[agent] = np.array(obs_vector, dtype=np.float32).copy()
            last_action[agent] = action
            last_action_mask[agent] = np.array(action_mask, dtype=np.float32).copy()
 

            # Send chosen action to env to take
            hearts_env.step(action)

    # Fixed this to make sure each agent fully adds their rewards to their trajectory
    # After the hand ends, each agent may still have one final action whose reward has not yet been added to the trajectory.
    # for agent in hearts_env.possible_agents:
    #     if (last_obs[agent] is not None and last_action[agent] is not None and last_action_mask[agent] is not None):
    #         final_reward = float(hearts_env._cumulative_rewards[agent])

    #         trajectories[agent]["obs"].append(last_obs[agent])
    #         trajectories[agent]["actions"].append(last_action[agent])
    #         trajectories[agent]["action_masks"].append(last_action_mask[agent])
    #         trajectories[agent]["rewards"].append(final_reward)


    # Return the full set of trajectories for the current hand
    return trajectories

# Replaced REINFORCE with actor-critic method due to complexity of Hearts
# Used batches as lots of games were played and model wasn't learning as fast as hoped
def update_policy(batch_trajectories):

    # Initialize lists
    all_obs = []
    all_actions = []
    all_action_masks = []
    all_dis_rewards = []
    

    # Separate all the trajectory data from each batch
    for hand_trajectories in batch_trajectories:
        # Each player has their own trajectory
        for agent in hand_trajectories:
            trajectory = hand_trajectories[agent]

            # If an agent took no actions due to early termination, skip update
            if len(trajectory["obs"]) == 0:
                print("No transitions for {agent} this round")
                continue

            # Initialize rewards array for each agent
            rewards = np.array(trajectory["rewards"], dtype=np.float32)

            # Call our discount function to modify the rewards
            discounted_rewards = discount_rewards(rewards, gamma=GAMMA)
            # Scale discounted_rewards to keep them in range of max points per hand
            # Removed for now as rewards are already normalized to the range of possible penalties in a round
            # discounted_rewards /= 26

            # Extend lists to hold new info
            all_obs.extend(trajectory["obs"])
            all_actions.extend(trajectory["actions"])
            all_action_masks.extend(trajectory["action_masks"])
            all_dis_rewards.extend(discounted_rewards)

    # If no data in this batch, return
    if len(all_obs) == 0:
        return 0.0, 0.0, 0.0
    
    # Convert to arrays
    obs = np.array(all_obs, dtype=np.float32)
    actions = np.array(all_actions, dtype=np.int32)
    action_masks = np.array(all_action_masks, dtype=np.float32)
    discounted_rewards = np.array(all_dis_rewards, dtype=np.float32)

    # Convert obs and rewards to tensors for actor-critic
    dis_rewards_tf = tf.convert_to_tensor(discounted_rewards, dtype=tf.float32)
    obs_tf = tf.convert_to_tensor(obs, dtype=tf.float32)
    action_masks_tf = tf.convert_to_tensor(action_masks, dtype=tf.float32)

    # Calculate loss from chosen action
    with tf.GradientTape() as tape:
        # Forward pass: Policy_model re-outputs probabilities for all 52 cards from policy and value 
        # probs = policy_model(obs_tf, training=True)

        logits = policy_model(obs_tf, training=True)
        values = tf.squeeze(value_model(obs_tf, training=True), axis=1)

        # # Remove illegal actions
        # masked_probs = probs * action_masks_tf
        # # Re-normalize legal actions
        # masked_prob_sums = tf.reduce_sum(masked_probs, axis=1, keepdims=True)
        # masked_probs = masked_probs / (masked_prob_sums + 1e-8)

        masked_logits = tf.where(action_masks_tf == 1.0, logits, tf.cast(-np.inf, logits.dtype))


        # # Note probability of chosen action for policy
        # action_one_hot = tf.one_hot(actions, NUM_CARDS)
        # # Find probability of chosen actions at each time step
        # chosen_action_probs = tf.reduce_sum(masked_probs * action_one_hot, axis=1)
        # # Convert the probabilities with log values for loss calculations
        # log_probs = tf.math.log(chosen_action_probs + 1e-8)
        log_probs = -tf.nn.sparse_softmax_cross_entropy_with_logits(labels=actions, logits=masked_logits)
        action_one_hot = tf.one_hot(actions, NUM_CARDS)

        # Find advantage from discounted rewards - baseline of value model
        advantages = dis_rewards_tf - tf.stop_gradient(values)
        # Normalize advantages to reduce variance
        advantages = ((advantages - tf.reduce_mean(advantages)) / ((tf.math.reduce_std(advantages)) + 1e-8))

        # Find loss
        policy_loss = -tf.reduce_mean(log_probs * advantages)
        value_loss = tf.reduce_mean(tf.square(dis_rewards_tf - values))

        # Total loss
        loss = policy_loss + VALUE_LOSS_COEFF * value_loss

        # For debugging:
        chosen_masks = tf.reduce_sum(action_masks_tf * action_one_hot, axis=1)
        if not np.all(chosen_masks.numpy() == 1):
            print("ERROR: trajectory contains illegal chosen action")

        # print("The following values should be extremely close to 1.0 (Final_Model.py -- update_policy)")
        # print(tf.reduce_sum(masked_probs, axis=1))

    # Now that we have computed loss, find and apply the gradients to both networks
    trainable_vars = policy_model.trainable_variables + value_model.trainable_variables
    grads = tape.gradient(loss, trainable_vars)
    optimizer.apply_gradients(zip(grads, trainable_vars))

    # For batching, sum rewards for batch:
    total_reward = 0.0
    for hand_trajectories in batch_trajectories:
        for agent in hand_trajectories:
            total_reward += float(np.sum(hand_trajectories[agent]["rewards"]))

    total_dis_reward = float(np.sum(discounted_rewards))

    # Return stats in case we need them
    return float(loss.numpy()), total_reward, total_dis_reward

# The code for the model to validate against random players
def evaluate_seat_vs_random(num_hands, candidate_seat = 0, candidate_policy="model", verbose=False, progress=None):

    if candidate_policy == "model":
        # Load the trained weights for the model
        load_trained_models()
    elif candidate_policy != "random":
        raise ValueError("Candidate_policy must be 'model' or 'random'")

    # Create a fresh environment
    hearts_env = env(verbose=verbose)

    candidate_agent = hearts_env.possible_agents[candidate_seat]

    if verbose:
        print("\n=== Evaluation vs Random Opponents ===")
        print(f"Hands: {num_hands}\n")

    candidate_total_points = 0
    candidate_win_share = 0.0

    # Track scores across hands as results of training
    previous_total_scores = np.zeros(4, dtype=np.int32) 

    hand_results = []

    # Play a number of hands equal to indicated value
    for hand in range(1, num_hands + 1):
        if verbose:
            print(f"\n=== Evaluation Hand {hand} / {num_hands} ===")
        # Reset the environment to deal a new hand
        hand_seed = EVAL_SEED + hand
        hearts_env.reset(seed=hand_seed)

        # Separate deterministic RNG stream for the trained model
        candidate_rng = np.random.default_rng(EVAL_SEED + 100000 + hand)

        # Each opponent seat has it's own deterministic rng stream
        opponent_rngs = {agent: np.random.default_rng(EVAL_SEED + 200000 + (hand * 10) + i) for i, agent in enumerate(hearts_env.possible_agents)}

        # Play one full hand
        for agent in hearts_env.agent_iter():
            # Get obs from environment 
            obs, reward, terminated, truncated, info = hearts_env.last()

            # If the current agent is terminated/truncated, it cannot play
            # Shouldn't be possible, but just in case
            if terminated or truncated:
                hearts_env.step(None)
                continue

            if agent == candidate_agent:
                # Choose action depending on which agent this is
                # If it's the trained agent:
                if candidate_policy == "model":
                    # Trained policy
                    obs_vec = obs["observation"]
                    action_mask = obs["action_mask"]
                    action = modelPolicy(obs_vec, action_mask, rng=candidate_rng)

                else:
                    # Random opponent
                    action = random_policy(obs, rng=candidate_rng)


            else:
                action = random_policy(obs, rng=opponent_rngs[agent])

            # Input card agent has selected to play
            hearts_env.step(action)

        # Cumulative score after the current hand
        current_total_scores = np.array([hearts_env.game.players[i].score for i in range(4)], dtype=np.int32)

        # Points assigned
        hand_scores = (current_total_scores - previous_total_scores)
        previous_total_scores = current_total_scores.copy()
        candidate_score = int(hand_scores[candidate_seat])
        candidate_total_points += candidate_score

        # Lower score wins
        winning_score = np.min(hand_scores)
        winners = np.where(hand_scores == winning_score)[0]

        # Split ties
        if candidate_seat in winners:
            candidate_win_share += 1.0 / len(winners)

        hand_results.append(hand_scores.copy())

        # Progress bar update
        if progress is not None:
            progress.update(1)

    # After all hands, compute average points per hand for each seat
    avg_points = candidate_total_points / float(num_hands)
    win_rate = candidate_win_share / float(num_hands)

    if verbose:
        # Print results
        print(f"Seat {candidate_seat} results:")
        print(f"  Total points:       {candidate_total_points}")
        print(f"  Avg points / hand:  {avg_points:.3f}")
        print(f"  Hand win rate:      {win_rate:.3f}")

    # Return values in case we need to save them
    return {
        "seat": candidate_seat,
        "agent": candidate_agent,
        "hands": num_hands,
        "total_points": candidate_total_points,
        "avg_points": avg_points,
        "win_rate": win_rate,
        "hand_results": hand_results,
    }    

# Move the model into different seats for training
def evaluate_all_seats(num_hands, candidate_policy="model", verbose=False):
    print("\n========================================")
    if candidate_policy == "model":
        print("       MODEL EVALUATION")
    else:
        print("       RANDOM EVALUATION")
    print("========================================")

    seat_results = []

    # Give model and random evaluations different progress labels
    if candidate_policy == "model":
        progress_description = "Evaluating model"
    else:
        progress_description = "Evaluating random"

    # Four seats, num_hands hands per seat
    progress = tqdm(total=num_hands * 4, desc=progress_description, unit="hand")

    # Evaluate the trained model once in each seat.
    for seat in range(4):
        result = evaluate_seat_vs_random(num_hands=num_hands, candidate_seat=seat, candidate_policy=candidate_policy, verbose=verbose, progress=progress)
        seat_results.append(result)

    progress.close()

    # Combine results across all four seats.
    total_points = sum(result["total_points"] for result in seat_results)

    total_win_share = sum(result["win_rate"] * result["hands"] for result in seat_results)

    total_hands = num_hands * 4

    overall_avg_points = total_points / float(total_hands)
    overall_win_rate = total_win_share / float(total_hands)

    # Print for debugging and evaluation
    print("\n========================================")
    print("         EVALUATION SUMMARY")
    print("========================================")

    for result in seat_results:
        print(
            f"Seat {result['seat']}: "
            f"avg points = {result['avg_points']:.3f}, "
            f"win rate = {result['win_rate']:.3f}"
        )

    print("\nOverall:")
    print(f"  Hands evaluated:    {total_hands}")
    print(f"  Avg points / hand:  {overall_avg_points:.3f}")
    print(f"  Hand win rate:      {overall_win_rate:.3f}")

    return {
        "seat_results": seat_results,
        "total_hands": total_hands,
        "avg_points": overall_avg_points,
        "win_rate": overall_win_rate,
    }

# The code to play against the model as a human
def play_against_model(num_hands, verbose=True):
    # Create a fresh environment
    hearts_env = env(verbose=verbose)

    # Load trained weights
    load_trained_models()

    # Get the human's seat placement in the environment
    human_index = get_human_index(hearts_env)

    # For the total number of hands input to be played:
    for hand in range(1, num_hands + 1):
        print(f"\n=== Starting Hand {hand} ===")#
        # Reset environment for new hand
        hearts_env.reset()

        previous_total_scores = [player.score for player in hearts_env.game.players]

        # Initialize list of passed cards and set pass_flag to false
        human_passed_cards: list[int] = []
        pass_results_shown = False

        # Loop over the hand until all agents are done
        for agent in hearts_env.agent_iter():
            # Get obs and reward info from the last step
            obs, reward, terminated, truncated, info = hearts_env.last()

            # If this agent is done, pass None
            if terminated or truncated:
                hearts_env.step(None)
                continue

            # If it's the human's turn
            if agent == HUMAN_AGENT:
                # Print game state
                phase = hearts_env.game.phase
                print_current_trick_state(hearts_env)

                # If it's the passing phase print the necessary info
                if phase == "Pass":
                    print_pass_phase_state(hearts_env, human_index, human_passed_cards)

                # If it's the play phase and the human hasn't seen the cards they were passed, show them
                else:
                    if not pass_results_shown:
                        print_pass_results(hearts_env, human_index)
                        pass_results_shown = True

                    # Otherwise show the current state of the game
                    print_current_trick_state(hearts_env)
                    print_full_hand(hearts_env, human_index)

                # Ask human for an action
                action = human_policy(obs)

                # If it's the pass phase, the action indicates a card to pass
                if phase == "Pass":
                    human_passed_cards.append(action)

            # If it's not the human's turn:
            else:
                # Use the trained model policy for all non-human agents
                obs_vec = obs["observation"]
                action_mask = obs["action_mask"]
                action = modelPolicy(obs_vec, action_mask)

            # Use the chosen action to take a step
            hearts_env.step(action)

        # After the hand ends, show the scores
        total_scores = [player.score for player in hearts_env.game.players]
        round_scores = [total - previous for total, previous in zip(total_scores, previous_total_scores)]

        print("\nHand complete.")
        print(f"Round Scores: {round_scores}")
        print(f"Total Scores: {total_scores}")

def compare_model_to_random(num_hands, verbose=True):

    model_results = evaluate_all_seats(num_hands=num_hands, candidate_policy="model", verbose=verbose)

    random_results = evaluate_all_seats(num_hands=num_hands, candidate_policy="random", verbose=verbose)

    print("\n========================================")
    print("       MODEL VS RANDOM BASELINE")
    print("========================================")

    print(
        f"Model avg points:  "
        f"{model_results['avg_points']:.3f}"
    )
    print(
        f"Random avg points: "
        f"{random_results['avg_points']:.3f}"
    )

    print(
        f"Model win rate:     "
        f"{model_results['win_rate']:.3f}"
    )
    print(
        f"Random win rate:    "
        f"{random_results['win_rate']:.3f}"
    )

    print(
        f"Point improvement:  "
        f"{random_results['avg_points'] - model_results['avg_points']:.3f}"
    )

    print(
        f"Win-rate improvement: "
        f"{model_results['win_rate'] - random_results['win_rate']:.3f}"
    )

    return {
        "model": model_results,
        "random": random_results
    }

# Need to load trained model weights before running them
def load_trained_models():
    policy_model.load_weights(SAVE_PATH_POLICY)
    value_model.load_weights(SAVE_PATH_VALUE)
    
# The outside loop that runs the training
# Current number of episodes (rounds) set to 1000
def run_model(num_episodes, verbose=True):
    hearts_env = env(verbose=verbose)  # creates the wrapped PettingZoo env (with TerminateIllegalWrapper etc.)
    
    global LEARNING_AGENT
    # Set the agent that will learn here
    LEARNING_AGENT = hearts_env.possible_agents[0]

    # Variables to save scoring history and batch trajectories
    history_round_scores = []
    history_total_scores = []
    batch_trajectories = []
    batch_index = 0
    flag = True
    print_counter = 0

    # For each round that was set:
    # Added tqdm progress bar to track training
    for episode in tqdm(range(1, num_episodes + 1), total=num_episodes, desc="Training", unit="hand"):

        # Play hand and get trajectories, then batch them
        episode_seed = BASE_SEED + episode
        trajectories = play_hand(hearts_env, seed=episode_seed)
        batch_trajectories.append(trajectories)

        # Debugging:
        '''for agent in hearts_env.possible_agents:
            print(
                agent,
                len(trajectories[agent]["obs"]),
                len(trajectories[agent]["actions"]),
                len(trajectories[agent]["action_masks"]),
                len(trajectories[agent]["rewards"])
            )
        '''

        # Get current scores from the HeartsEngine:
        round_scores = hearts_env.last_round_scores
        total_scores = [hearts_env.game.players[i].score for i in range(4)]

        # Save the current scores
        history_round_scores.append(round_scores)
        history_total_scores.append(total_scores)

        # Diagnostic log data, every 100 rounds, print the data for 10 rounds
        if verbose and (episode % 100 == 0 or flag == True):     
            print(f"Episode {episode:4d}")

            total_transitions = sum(len(trajectories[agent]["obs"]) for agent in hearts_env.possible_agents)

            print(f"Transitions: {total_transitions:3d}")
            print(f"Round Scores: {round_scores}")
            print(f"Total Score: {total_scores}")

            flag = True

            print_counter += 1
            if print_counter == 10:
                print_counter = 0
                flag = False

        # If the current batch size has been met, determine the round batch info
        if len(batch_trajectories) == BATCH_SIZE:
            batch_index += 1
            loss, batch_total_reward, batch_total_discounted_rewards = update_policy(batch_trajectories)
            if verbose and batch_index % 20 == 0:
                print(f"Batch {batch_index}")
                print(f"Total Reward: {batch_total_reward:6.2f}")
                print(f"Loss: {loss:8.4f}")

            batch_trajectories = []

    # If the episodes end before the final batch can be filled, make a smaller batch
    if len(batch_trajectories) > 0:
        batch_index += 1
        loss, batch_total_reward, batch_total_discounted_rewards = update_policy(batch_trajectories)
        if verbose and batch_index % 20 == 0:
            print(f"Batch {batch_index}")
            print(f"Total Reward: {batch_total_reward:6.2f}")
            print(f"Loss: {loss:8.4f}")
        
    # Save the scores:
    print("Saving weights from training")
    policy_model.save_weights(SAVE_PATH_POLICY)
    value_model.save_weights(SAVE_PATH_VALUE)


if __name__ == "__main__":
    # Added quiet mode to reduce cout when training
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true", help="Suppress per-hand diagnostic output")
    args = parser.parse_args()

    verbose = not args.quiet

    mode = input("Enter 'train' to train the model, 'val' to validate the model's training, or 'play' to play against model: ").strip().lower()

    if mode == "train":
        run_model(num_episodes=10000, verbose=verbose)

    elif mode == "val":
        compare_model_to_random(num_hands=1000, verbose=verbose)

    elif mode == "play":
        play_against_model(num_hands=1, verbose=True)

    else:
        print("Unknown mode")