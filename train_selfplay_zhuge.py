import os
import sys
import pathlib

ROOT_DIR = pathlib.Path(__file__).parent.parent.resolve()
AGENTS_DIR = ROOT_DIR / "3600-agents"
if str(AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR))

# Put that directory on sys.path so we can import model, encode, mcts from there
sys.path.insert(0, str(AGENTS_DIR))

import argparse
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from game.board import Board
from game.game_map import GameMap
from game.trapdoor_manager import TrapdoorManager
from game.enums import Result, ResultArbiter, WinReason, MoveType
import random

# 🔥 Use Zhuge Liang's components, not Sun_Tzu's
from Zhuge_Liang.model import AlphaChickenNet
from Zhuge_Liang.encode import encode_board
from Zhuge_Liang.mcts import MCTS, DIRECTIONS, MOVE_TYPES, move_to_index

# ---------- Global constants ----------

BOARD_SIZE = 8
MAX_HALFMOVES = 80  # 40 turns per player; engine also limits turns internally


# ---------- Trapdoor belief helpers (duplicate of what you use in agent.py) ----------

def _distance_to_edge(x: int, y: int) -> int:
    return min(x, BOARD_SIZE - 1 - x, y, BOARD_SIZE - 1 - y)


def init_trap_belief(color: str) -> np.ndarray:
    """
    Initialize prior P(trapdoor | color) over the board, matching the spec's
    center weighting and color constraints.
    """
    belief = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    target_parity = 0 if color == "white" else 1

    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            if (x + y) % 2 != target_parity:
                continue

            d = _distance_to_edge(x, y)
            if d in (0, 1):
                w = 0.0
            elif d == 2:
                w = 1.0
            else:  # d == 3 (center ring)
                w = 2.0
            belief[y, x] = w

    s = belief.sum()
    if s == 0:
        # Fallback: uniform over correct-color squares
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if (x + y) % 2 == target_parity:
                    belief[y, x] = 1.0
        s = belief.sum()

    belief /= s
    return belief


def _detection_probs(dx: int, dy: int) -> Tuple[float, float]:
    """
    Given relative offset from trapdoor (dx = tx-sx, dy = ty-sy),
    return (p_hear, p_feel) as per spec.
    """
    ax, ay = abs(dx), abs(dy)

    # Shares an edge
    if ax + ay == 1:
        return 0.5, 0.3

    # Diagonal neighbor
    if ax == 1 and ay == 1:
        return 0.25, 0.15

    # Edge-of-edge: (±2,0), (0,±2), (±2,±1), (±1,±2)
    if (ax == 2 and ay == 0) or (ax == 0 and ay == 2) or \
       (ax == 2 and ay == 1) or (ax == 1 and ay == 2):
        return 0.1, 0.0

    return 0.0, 0.0


def update_trap_belief(
    belief: np.ndarray,
    heard: bool,
    felt: bool,
    sensor_pos: Tuple[int, int],
) -> np.ndarray:
    """
    Bayes update of P(trapdoor at (x,y)) given a new observation (heard/felt)
    at current chicken location sensor_pos.
    """
    sx, sy = sensor_pos
    new_belief = np.zeros_like(belief)
    eps = 1e-12

    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            prior = belief[y, x]
            if prior <= 0.0:
                continue

            dx = x - sx
            dy = y - sy

            p_h, p_f = _detection_probs(dx, dy)

            if p_h == 0.0 and heard:
                L_h = 0.0
            elif p_h == 1.0 and not heard:
                L_h = 0.0
            else:
                L_h = p_h if heard else (1.0 - p_h)

            if p_f == 0.0 and felt:
                L_f = 0.0
            elif p_f == 1.0 and not felt:
                L_f = 0.0
            else:
                L_f = p_f if felt else (1.0 - p_f)

            L = L_h * L_f
            new_belief[y, x] = prior * L

    s = new_belief.sum()
    if s < eps:
        # Observation gave no useful information; keep prior.
        return belief

    new_belief /= s
    return new_belief


# ---------- Reward shaping ----------

def compute_z(
    result_for_A: int,   # +1 A wins, -1 B wins, 0 draw
    is_A_position: bool,
    game_length: int,    # number of half-moves T
    reward_mode: str,
    lambda_trap: float = 1.0,
    eggs_A: int = 0,
    eggs_B: int = 0,
    explore_A: float = 0.0,
    explore_B: float = 0.0,
    revisit_norm_A: float = 0.0,
    revisit_norm_B: float = 0.0,
    lambda_egg: float = 1.0,
    lambda_explore: float = 0.7,
    revisit_weight: float = 1.3,
) -> float:
    """
    Compute training target z for a single position.

    Components:
      - base:       win/loss (+1/-1/0)
      - egg_term:   encourages sheer number of eggs laid by the current side
    """
    # Base win/loss
    if result_for_A == 0:
        base = 0.0
    else:
        base = float(result_for_A if is_A_position else -result_for_A)
    #base = 0.0
    # Sheer egg count: reward my eggs, independent of opponent
    my_eggs = eggs_A if is_A_position else eggs_B
    egg_norm = my_eggs / 31.0  # normalize by max turns/eggs
    egg_term = lambda_egg * egg_norm

    if is_A_position:
        raw_explore = explore_A
        raw_revisit = revisit_norm_A
    else:
        raw_explore = explore_B
        raw_revisit = revisit_norm_B

    explore_term = lambda_explore * raw_explore

    revisit_term = -revisit_weight * raw_revisit


    shaped = base #+ egg_term + explore_term + revisit_term

    if reward_mode == "sun_tzu":
        return shaped

    if reward_mode == "hannibal":
        scale = 1.0 + lambda_trap * (MAX_HALFMOVES - game_length) / MAX_HALFMOVES
        return shaped * scale

    return shaped


# ---------- Dataset ----------

class SelfPlayDataset(Dataset):
    def __init__(self, states: np.ndarray, values: np.ndarray, policies: np.ndarray):
        """
        states:   (N, C, 8, 8)
        values:   (N,)
        policies: (N, 12)
        """
        self.states = states
        self.values = values
        self.policies = policies

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        x = torch.tensor(self.states[idx], dtype=torch.float32)
        v = torch.tensor(self.values[idx], dtype=torch.float32)
        p = torch.tensor(self.policies[idx], dtype=torch.float32)
        return x, v, p


# ---------- Engine helpers ----------

def init_new_game(play_time: float = 360.0, build_history: bool = False):
    """
    Create a new game environment: GameMap, TrapdoorManager, Board,
    choose spawns and trapdoors, and start both chickens.

    Returns:
      board, trapdoor_manager, spawns
    """
    game_map = GameMap()
    trapdoor_manager = TrapdoorManager(game_map)
    board = Board(game_map, play_time, build_history=build_history)

    spawns = trapdoor_manager.choose_spawns()
    trapdoor_manager.choose_trapdoors()

    # Player A on spawns[0], Player B on spawns[1]
    board.chicken_player.start(spawns[0], 0)  # A
    board.chicken_enemy.start(spawns[1], 1)   # B

    return board, trapdoor_manager, spawns


def map_result_to_A(board: Board) -> int:
    """
    Map the engine's Result (PLAYER/ENEMY/TIE) + board.is_as_turn
    to +1/-1/0 from A's perspective, copying gameplay.py logic.
    """
    win_result = board.get_winner()
    if win_result is None:
        return 0

    winner = ResultArbiter.TIE

    if board.is_as_turn:
        if win_result == Result.PLAYER:
            winner = ResultArbiter.PLAYER_B
        elif win_result == Result.ENEMY:
            winner = ResultArbiter.PLAYER_A
    else:
        if win_result == Result.PLAYER:
            winner = ResultArbiter.PLAYER_A
        elif win_result == Result.ENEMY:
            winner = ResultArbiter.PLAYER_B

    if winner == ResultArbiter.PLAYER_A:
        return 1
    elif winner == ResultArbiter.PLAYER_B:
        return -1
    else:
        return 0


# ---------- Self-play for ONE game ----------

def selfplay_one_game(
    net: AlphaChickenNet,
    device: torch.device,
    reward_mode: str,
    lambda_trap: float = 1.0,
    num_simulations: int = 200,
    force_eggs: bool = False,
    force_egg_prob: float = 0.5,
    no_turds: bool = False,
) -> Tuple[List[np.ndarray], List[bool], List[np.ndarray], int, int, int, float, float, float, float]:
    """
    Run one self-play game with symmetric agents using the same net+MCTS.

    Returns:
      states:       list of (C,8,8) arrays, one per half-move
      is_A_list:    list of booleans; True if that position was from A's perspective
      pis:          list of (12,) numpy arrays, MCTS visit-count policies at root
      result_for_A: +1/-1/0
      eggs_A:       total eggs laid by A
      eggs_B:       total eggs laid by B
    """
    board, trapdoor_manager, spawns = init_new_game(play_time=360.0, build_history=False)
    spawn_A, spawn_B = spawns

    # separate beliefs for physical A and B
    belief_A_white = init_trap_belief("white")
    belief_A_black = init_trap_belief("white")
    belief_B_white = init_trap_belief("white")
    belief_B_black = init_trap_belief("white")

    mcts = MCTS(net, device, c_puct=1.5)

    states: List[np.ndarray] = []
    is_A_list: List[bool] = []
    pis: List[np.ndarray] = []

    visited_A: set[Tuple[int, int]] = set()
    visited_B: set[Tuple[int, int]] = set()
    steps_A = 0
    steps_B = 0
    
    halfmove = 0

    while halfmove < MAX_HALFMOVES and not board.is_game_over():
        # Current physical player: A if board.is_as_turn is True, else B
        current_is_A = bool(board.is_as_turn)

        if current_is_A:
            trap_white = belief_A_white
            trap_black = belief_A_black
            my_start = spawn_A
            opp_start = spawn_B
        else:
            trap_white = belief_B_white
            trap_black = belief_B_black
            my_start = spawn_B
            opp_start = spawn_A

        # sample trapdoor signals
        player_loc = board.chicken_player.get_location()

        if current_is_A:
            visited_A.add(player_loc)
            steps_A += 1
        else:
            visited_B.add(player_loc)
            steps_B += 1
        # Always use trapdoor sensors in this version
        sensor_data = trapdoor_manager.sample_trapdoors(player_loc)
        (heard_w, felt_w) = sensor_data[0]
        (heard_b, felt_b) = sensor_data[1]

        #trap_white = update_trap_belief(trap_white, heard_w, felt_w, player_loc)
        #trap_black = update_trap_belief(trap_black, heard_b, felt_b, player_loc)

        # store updated beliefs back
        if current_is_A:
            belief_A_white, belief_A_black = trap_white, trap_black
        else:
            belief_B_white, belief_B_black = trap_white, trap_black

        # encode state from current player's perspective
        planes = encode_board(board, trap_white, trap_black, my_start, opp_start)
        states.append(planes)
        is_A_list.append(current_is_A)

        # choose move with MCTS
        def fake_time_left():
            return 999.0

        move, pi = mcts.select_move(
            root_board=board,
            trap_belief_white=trap_white,
            trap_belief_black=trap_black,
            my_start=my_start,
            opp_start=opp_start,
            time_left=fake_time_left,
            num_simulations=num_simulations,
            return_pi=True,
            add_noise=True,
        )

        legal_moves = board.get_valid_moves()

        # 🔥 (Warmup) optionally forbid turds entirely

        if no_turds:
            non_turd_moves = [m for m in legal_moves if m[1] != MoveType.TURD]
            if non_turd_moves:
                # If MCTS chose a turd, override it with a non-turd move
                if move[1] == MoveType.TURD:
                    move = random.choice(non_turd_moves)

                # Also strip turd mass out of π for training
                pi_no_turds = pi.copy()
                for mt in [MoveType.TURD]:
                    for d in DIRECTIONS:
                        idx = move_to_index((d, mt))
                        pi_no_turds[idx] = 0.0
                s = pi_no_turds.sum()
                if s > 0:
                    pi = pi_no_turds / s
                else:
                    # Fallback: uniform over non-turd moves if everything got zeroed
                    pi = np.zeros_like(pi)
                    for m in non_turd_moves:
                        pi[move_to_index(m)] = 1.0 / len(non_turd_moves)

        # 🔥 (Warmup) occasionally force a legal EGG move so the net sees eggs
        if force_eggs:
            egg_moves = [m for m in legal_moves if m[1] == MoveType.EGG]
            if egg_moves and random.random() < force_egg_prob:
                move = random.choice(egg_moves)

        pis.append(pi)

        dir_enum, move_type = move
        valid = board.apply_move(dir_enum, move_type, timer=0.0)

        if not valid:
            board.set_winner(Result.ENEMY, WinReason.INVALID_TURN)
            board.is_as_turn = not board.is_as_turn
            break
        """
        new_loc = board.chicken_player.get_location()
        if trapdoor_manager.is_trapdoor(new_loc):
            board.chicken_player.reset_location()
            board.chicken_enemy.increment_eggs_laid(-1 * board.game_map.TRAPDOOR_PENALTY)
            board.found_trapdoors.add(new_loc)
        """
        halfmove += 1

        if not board.is_game_over():
            board.reverse_perspective()

    result_for_A = map_result_to_A(board)

    # eggs laid by physical A / B
    if getattr(board.chicken_player, "is_player_a", False):
        eggs_A = board.chicken_player.get_eggs_laid()
        eggs_B = board.chicken_enemy.get_eggs_laid()
    else:
        eggs_A = board.chicken_enemy.get_eggs_laid()
        eggs_B = board.chicken_player.get_eggs_laid()

    explore_A = len(visited_A) / 64.0 if visited_A else 0.0
    explore_B = len(visited_B) / 64.0 if visited_B else 0.0

    revisit_A = max(0, steps_A - len(visited_A))
    revisit_B = max(0, steps_B - len(visited_B))
    revisit_norm_A = (revisit_A / steps_A) if steps_A > 0 else 0.0
    revisit_norm_B = (revisit_B / steps_B) if steps_B > 0 else 0.0

    if random.random() < 0.1:
        print(f"[DEBUG] Self-play eggs: A={eggs_A}, B={eggs_B}")
    return states, is_A_list, pis, result_for_A, eggs_A, eggs_B, explore_A, explore_B, revisit_norm_A, revisit_norm_B



# ---------- Training loop ----------

def train(
    reward_mode: str,
    out_model_path: str,
    episodes: int = 50,
    batch_size: int = 64,
    num_simulations: int = 200,
):
    device = torch.device("cpu")
    in_channels = 17
    net = AlphaChickenNet(in_channels=in_channels, num_actions=12).to(device)

    # Warm start if a previous model exists
    if os.path.exists(out_model_path):
        print(f"Loading existing model from {out_model_path} to continue training...")
        state_dict = torch.load(out_model_path, map_location=device)
        net.load_state_dict(state_dict)

    optimizer = optim.Adam(net.parameters(), lr=1e-3)
    mse = nn.MSELoss()

    all_states: List[np.ndarray] = []
    all_values: List[float] = []
    all_policies: List[np.ndarray] = []

    wins_A = 0
    wins_B = 0
    draws = 0

    # 🔥 How many episodes to force eggs and disallow turds
    egg_forcing_episodes = min(episodes // 2, 200)

    for episode in range(episodes):
        force_eggs = False#episode < egg_forcing_episodes
        no_turds = False #episode < egg_forcing_episodes
        force_egg_prob = 0.8  # 50% of the time, if an egg move exists

        # Strong egg reward when forcing eggs / no turds
        if force_eggs:
            lambda_egg = 1.0   # strong egg incentive early
        else:
            lambda_egg = 0.5   # moderate later

        tag = []
        if force_eggs:
            tag.append("FORCING EGGS")
        if no_turds:
            tag.append("NO TURDS")
        if not tag:
            tag.append("normal")

        print(f"[{reward_mode}] Self-play game {episode+1}/{episodes}... ({', '.join(tag)}, lambda_egg={lambda_egg})")

        net.eval()
        states, is_A_list, pis, result_for_A, eggs_A, eggs_B, explore_A, explore_B, revisit_norm_A, revisit_norm_B = selfplay_one_game(
            net=net,
            device=device,
            reward_mode=reward_mode,
            lambda_trap=1.0,
            num_simulations=num_simulations,
            force_eggs=force_eggs,
            force_egg_prob=force_egg_prob,
            no_turds=no_turds,
        )
        T = len(states)

        if result_for_A == 1:
            wins_A += 1
        elif result_for_A == -1:
            wins_B += 1
        else:
            draws += 1

        if (episode + 1) % 20 == 0:
            print(f"After {episode+1} games: A wins: {wins_A}, B wins: {wins_B}, draws: {draws}")

        for t in range(T):
            z = compute_z(
                result_for_A=result_for_A,
                is_A_position=is_A_list[t],
                game_length=T,
                reward_mode=reward_mode,
                lambda_trap=1.0,
                eggs_A=eggs_A,
                eggs_B=eggs_B,
                lambda_egg=lambda_egg,
                explore_A=explore_A,
                explore_B=explore_B,
                revisit_norm_A=revisit_norm_A,
                revisit_norm_B=revisit_norm_B,
            )
            all_states.append(states[t])
            all_values.append(z)
            all_policies.append(pis[t])

        # Train every few games
        if (episode + 1) % 50 == 0 and all_states:
            print(f"[{reward_mode}] Training on {len(all_states)} positions...")
            states_arr = np.stack(all_states)
            values_arr = np.array(all_values, dtype=np.float32)
            policies_arr = np.stack(all_policies)

            dataset = SelfPlayDataset(states_arr, values_arr, policies_arr)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            net.train()
            total_loss = 0.0
            for X, y_val, y_pi in dataloader:
                optimizer.zero_grad()
                X = X.to(device)
                y_val = y_val.to(device)
                y_pi = y_pi.to(device)

                policy_logits, value_pred = net(X)
                value_pred = value_pred.squeeze(-1)  # (batch,)

                # Value loss
                value_loss = mse(value_pred, y_val)

                # Policy loss: cross-entropy between target π and softmax(logits)
                log_probs = torch.log_softmax(policy_logits, dim=-1)
                policy_loss = -(y_pi * log_probs).sum(dim=-1).mean()

                loss = value_loss + policy_loss

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            print(f"[{reward_mode}] After {episode+1} games: loss = {avg_loss:.4f}")
            all_states.clear()
            all_values.clear()
            all_policies.clear()

    torch.save(net.state_dict(), out_model_path)
    print(f"[{reward_mode}] Saved trained model to {out_model_path}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sun_tzu", "hannibal"], default="sun_tzu")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--sims", type=int, default=200)
    args = parser.parse_args()

    if args.out is None:
        if args.mode == "sun_tzu":
            out_path = "model_zhuge.pt"
        else:
            out_path = "model_zhuge_hannibal.pt"
    else:
        out_path = args.out

    train(
        reward_mode=args.mode,
        out_model_path=out_path,
        episodes=args.episodes,
        num_simulations=args.sims,
    )
