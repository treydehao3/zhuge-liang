# agent.py
from collections.abc import Callable
from collections import deque
from typing import List, Tuple, Optional

import numpy as np
import torch
import pathlib

from game import board as board_mod, enums

from .model import AlphaChickenNet
from .mcts import MCTS  # encode_board is used inside mcts via import

BOARD_SIZE = 8

TRAP_THRESHOLD = 0.5  # tweakable: how high belief must be before we treat a square as 'trap'

def move_target(pos: tuple[int, int], direction: enums.Direction) -> tuple[int, int]:
    """
    Given a position and a direction, return the target square.
    """
    x, y = pos
    if direction == enums.Direction.UP:
        return (x, y - 1)
    if direction == enums.Direction.DOWN:
        return (x, y + 1)
    if direction == enums.Direction.LEFT:
        return (x - 1, y)
    if direction == enums.Direction.RIGHT:
        return (x + 1, y)
    return pos


def is_square_standable(
    b: board_mod.Board,
    pos: tuple[int, int],
    trap_belief_white: np.ndarray,
    trap_belief_black: np.ndarray,
    trap_threshold: float = TRAP_THRESHOLD,
) -> bool:
    """
    Can we stand on this square, considering *opponent* eggs/turds and trap beliefs?
    This is used for planning, not for enforcing engine rules (engine already filters illegal moves).
    """
    x, y = pos
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        return False

    # 1. Enemy eggs/turds occupy the square: we can't stand there
    if (x, y) in b.eggs_enemy:
        return False
    if (x, y) in b.turds_enemy:
        return False

    # 2. Any adjacent enemy turd makes this square forbidden (shares an edge)
    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        nx, ny = x + dx, y + dy
        if (nx, ny) in b.turds_enemy:
            return False

    # 3. High trap belief: don't step where we strongly believe a trapdoor is
    parity = (x + y) % 2
    if parity == 0:  # white square
        if trap_belief_white is not None and trap_belief_white[y, x] > trap_threshold:
            return False
    else:  # black square
        if trap_belief_black is not None and trap_belief_black[y, x] > trap_threshold:
            return False

    return True


def shortest_safe_distance_to_unvisited(
    start_pos: tuple[int, int],
    b: board_mod.Board,
    visited: set[tuple[int, int]],
    trap_belief_white: np.ndarray,
    trap_belief_black: np.ndarray,
    trap_threshold: float = TRAP_THRESHOLD,
) -> Optional[int]:
    """
    BFS over the board to find the shortest *safe* distance from start_pos
    to any unvisited square.

    Safe means:
      - not blocked by opponent eggs/turds,
      - not adjacent to opponent turds,
      - not high trap belief.

    Returns:
      distance in steps, or None if no unvisited square is safely reachable.
    """
    if not visited:
        # No visited info -> everything is unvisited, distance 0
        return 0

    # Build the set of unvisited squares
    unvisited = [
        (x, y)
        for x in range(BOARD_SIZE)
        for y in range(BOARD_SIZE)
        if (x, y) not in visited
    ]
    if not unvisited:
        return None

    target_set = set(unvisited)

    q = deque()
    q.append((start_pos, 0))
    seen = {start_pos}

    while q:
        pos, dist = q.popleft()
        if pos in target_set and pos not in visited:
            return dist

        x, y = pos
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = x + dx, y + dy
            npos = (nx, ny)
            if npos in seen:
                continue
            if not is_square_standable(b, npos, trap_belief_white, trap_belief_black, trap_threshold):
                continue
            seen.add(npos)
            q.append((npos, dist + 1))

    return None

def move_target(pos: tuple[int, int], direction: enums.Direction) -> tuple[int, int]:
    """
    Given a position and a direction, return the target square.
    """
    x, y = pos
    if direction == enums.Direction.UP:
        return (x, y - 1)
    if direction == enums.Direction.DOWN:
        return (x, y + 1)
    if direction == enums.Direction.LEFT:
        return (x - 1, y)
    if direction == enums.Direction.RIGHT:
        return (x + 1, y)
    return pos

def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def closest_unvisited_distance(
    current_pos: tuple[int, int],
    visited: set[tuple[int, int]],
) -> Optional[int]:
    """
    Compute the minimum Manhattan distance from current_pos
    to any unvisited square on the board. Returns None if everything is visited.
    """
    unvisited = [
        (x, y)
        for x in range(BOARD_SIZE)
        for y in range(BOARD_SIZE)
        if (x, y) not in visited
    ]
    if not unvisited:
        return None
    return min(manhattan(current_pos, u) for u in unvisited)


def is_good_egg_square(
    b: board_mod.Board,
    pos: tuple[int, int],
    my_start: tuple[int, int],
) -> bool:
    """
    Heuristic: should we lay an egg on this square?

    Conditions:
      - Square is of my color (i+j parity matches my starting square).
      - Square is empty (no egg or turd from either player).
    """
    x, y = pos
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        return False

    # Color parity: assume my starting square parity defines "my" color
    sx, sy = my_start
    my_parity = (sx + sy) % 2
    if ((x + y) % 2) != my_parity:
        return False

    # Check emptiness: no eggs or turds on either side
    if (x, y) in b.eggs_player:
        return False
    if (x, y) in b.eggs_enemy:
        return False
    if (x, y) in b.turds_player:
        return False
    if (x, y) in b.turds_enemy:
        return False

    return True


def choose_num_sims(board: board_mod.Board, time_left: Callable) -> int:
    """
    Decide how many MCTS simulations to run based on game phase and remaining time.
    """
    t = getattr(board, "turn_count", 0)  # half-moves played so far
    max_turns = getattr(board, "MAX_TURNS", 80)  # total half-moves
    remaining_time = time_left()  # seconds

    # Emergency: very low time, don't risk timeout
    if remaining_time < 0.5:
        return 100
    if remaining_time < 1.0:
        return 200

    # Normalize phase: 0.0 = start, 1.0 = end
    phase = t / max_turns if max_turns > 0 else 0.0

    # Early game: low to medium sims
    if phase < 0.25:
        # If we have plenty of time, still don't overspend
        if remaining_time > 10.0:
            return 400
        else:
            return 300

    # Midgame: spend more sims, but cap by remaining_time
    if phase < 0.75:
        if remaining_time > 10.0:
            return 2000
        elif remaining_time > 5.0:
            return 1500
        else:
            return 800

    # Endgame: again, don't go crazy
    if remaining_time > 8.0:
        return 800
    elif remaining_time > 4.0:
        return 500
    else:
        return 300

def _distance_to_edge(x: int, y: int) -> int:
    """
    Minimum distance from (x,y) to any edge on an 8x8 board.
    Used for center-weighted trapdoor prior.
    """
    return min(x, BOARD_SIZE - 1 - x, y, BOARD_SIZE - 1 - y)


def init_trap_belief(color: str) -> np.ndarray:
    """
    Center-weighted prior P(trapdoor | color), matching the spec heuristic:
      - edge (dist 0,1)  -> weight 0
      - ring 2 (dist 2)  -> weight 1
      - center (dist 3)  -> weight 2
    Only squares of the appropriate color (white/black) get non-zero weight.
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
            else:  # d == 3, the 4 central squares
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


def _detection_probs(dx: int, dy: int) -> tuple[float, float]:
    """
    Given relative offset from trapdoor (dx = tx-sx, dy = ty-sy),
    return (p_hear, p_feel) according to the spec.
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
    sensor_pos: tuple[int, int],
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
        # Observation provided no useful discrimination (or conflict); keep prior.
        return belief

    new_belief /= s
    return new_belief


def _is_locked(belief: np.ndarray) -> bool:
    """
    Check if a belief map is essentially one-hot (trapdoor location known).
    """
    return np.count_nonzero(belief > 0.999) == 1


class PlayerAgent:
    def __init__(self, initial_board: board_mod.Board, time_left: Callable):
        self.device = torch.device("cpu")

        # Trapdoor beliefs
        self.trap_belief_white = init_trap_belief("white")
        self.trap_belief_black = init_trap_belief("black")

        # Starting squares from the initial board snapshot
        self.my_start = initial_board.chicken_player.get_location()
        self.opp_start = initial_board.chicken_enemy.get_location()
        # Track which squares we've been to (for exploration heuristic)
        self.visited: set[tuple[int, int]] = {self.my_start}

        # Track our own last intended target (to detect our trapdoor hits)
        self.last_target: tuple[int, int] = self.my_start

        # Track opponent last seen position (for opponent trapdoor narrowing)
        self.opp_last_pos: tuple[int, int] = self.opp_start

        in_channels = 17 # must match Zhuge_Liang/encode.py
        self.net = AlphaChickenNet(in_channels=in_channels, num_actions=12).to(self.device)

        # Load model.pt from the same directory as this agent.py file
        model_path = pathlib.Path(__file__).with_name("model.pt")
        try:
            state_dict = torch.load(str(model_path), map_location=self.device)
            self.net.load_state_dict(state_dict)
            print(f"[Zhuge_Liang] Loaded model from {model_path}")
        except FileNotFoundError:
            print(f"[Zhuge_Liang] WARNING: model.pt not found at {model_path}, using random weights.")

        self.net.eval()
        self.mcts = MCTS(self.net, self.device, c_puct=1.5)

    def play(
        self,
        b: board_mod.Board,
        sensor_data: List[Tuple[bool, bool]],
        time_left: Callable,
    ):
        cur_pos = b.chicken_player.get_location()
        cur_opp_pos = b.chicken_enemy.get_location()
        # Mark our current location as visited
        self.visited.add(cur_pos)

        # --- Detect our own trapdoor hit: teleport back to start ---
        if cur_pos == self.my_start and self.last_target != self.my_start:
            tx, ty = self.last_target
            parity = (tx + ty) % 2  # 0 = white, 1 = black

            if parity == 0:
                # Lock white trapdoor to (tx,ty)
                self.trap_belief_white[:, :] = 0.0
                self.trap_belief_white[ty, tx] = 1.0
            else:
                # Lock black trapdoor to (tx,ty)
                self.trap_belief_black[:, :] = 0.0
                self.trap_belief_black[ty, tx] = 1.0

        # --- Detect opponent teleport: narrow candidate trapdoor neighbors ---
        if cur_opp_pos == self.opp_start and self.opp_last_pos != self.opp_start:
            px, py = self.opp_last_pos

            neighbor_candidates: List[tuple[int, int]] = []
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                nx, ny = px + dx, py + dy
                if 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE:
                    neighbor_candidates.append((nx, ny))

            # Narrow white-trapdoor belief
            allowed_white = [(x, y) for (x, y) in neighbor_candidates if (x + y) % 2 == 0]
            if allowed_white:
                new_white = np.zeros_like(self.trap_belief_white)
                for (x, y) in allowed_white:
                    new_white[y, x] = self.trap_belief_white[y, x]
                s = new_white.sum()
                if s > 0:
                    new_white /= s
                    self.trap_belief_white = new_white

            # Narrow black-trapdoor belief
            allowed_black = [(x, y) for (x, y) in neighbor_candidates if (x + y) % 2 == 1]
            if allowed_black:
                new_black = np.zeros_like(self.trap_belief_black)
                for (x, y) in allowed_black:
                    new_black[y, x] = self.trap_belief_black[y, x]
                s = new_black.sum()
                if s > 0:
                    new_black /= s
                    self.trap_belief_black = new_black

        # --- Update beliefs from current sensor reading, unless locked ---
        (heard_white, felt_white) = sensor_data[0]
        (heard_black, felt_black) = sensor_data[1]

        if not _is_locked(self.trap_belief_white):
            self.trap_belief_white = update_trap_belief(
                self.trap_belief_white,
                heard_white,
                felt_white,
                cur_pos,
            )

        if not _is_locked(self.trap_belief_black):
            self.trap_belief_black = update_trap_belief(
                self.trap_belief_black,
                heard_black,
                felt_black,
                cur_pos,
            )
        legal_moves = b.get_valid_moves()

        # --- Heuristic 1: egg on a good, unvisited target square ---
        unvisited_egg_moves: List[tuple[enums.Direction, enums.MoveType]] = []
        all_egg_moves: List[tuple[enums.Direction, enums.MoveType]] = []

        for m in legal_moves:
            d, mt = m
            if mt == enums.MoveType.EGG and is_good_egg_square(b, cur_pos, self.my_start):
                all_egg_moves.append(m)
                tx, ty = move_target(cur_pos, d)
                if (tx, ty) not in self.visited:
                    unvisited_egg_moves.append(m)

        move = None

        if unvisited_egg_moves:
            move = unvisited_egg_moves[0]
        elif all_egg_moves:
            move = all_egg_moves[0]
        else:
            # --- Heuristic 2: prefer moves that go to unvisited squares ---
            unvisited_moves: List[tuple[enums.Direction, enums.MoveType]] = []
            for m in legal_moves:
                d, mt = m
                tx, ty = move_target(cur_pos, d)
                if (tx, ty) not in self.visited:
                    # Also require the target to be standable (trap-aware)
                    if is_square_standable(
                        b,
                        (tx, ty),
                        self.trap_belief_white,
                        self.trap_belief_black,
                        TRAP_THRESHOLD,
                    ):
                        unvisited_moves.append(m)

            if unvisited_moves:
                move = unvisited_moves[0]
            else:
                # --- Heuristic 3: all neighbors visited; go towards nearest *reachable* unvisited square ---
                # For each legal move, compute shortest safe distance to any unvisited square
                best_moves: List[tuple[enums.Direction, enums.MoveType]] = []
                best_dist: Optional[int] = None

                for m in legal_moves:
                    d, mt = m
                    tx, ty = move_target(cur_pos, d)
                    target_pos = (tx, ty)

                    if not is_square_standable(
                        b,
                        target_pos,
                        self.trap_belief_white,
                        self.trap_belief_black,
                        TRAP_THRESHOLD,
                    ):
                        continue

                    dist = shortest_safe_distance_to_unvisited(
                        start_pos=target_pos,
                        b=b,
                        visited=self.visited,
                        trap_belief_white=self.trap_belief_white,
                        trap_belief_black=self.trap_belief_black,
                        trap_threshold=TRAP_THRESHOLD,
                    )

                    if dist is None:
                        continue  # no reachable unvisited square from this move

                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_moves = [m]
                    elif dist == best_dist:
                        best_moves.append(m)

                if best_moves:
                    move = best_moves[0]
                else:
                    # --- Fallback: let MCTS handle the weird/no-exploration case ---
                    sims = choose_num_sims(b, time_left)
                    move = self.mcts.select_move(
                        root_board=b,
                        trap_belief_white=self.trap_belief_white,
                        trap_belief_black=self.trap_belief_black,
                        my_start=self.my_start,
                        opp_start=self.opp_start,
                        time_left=time_left,
                        num_simulations=sims,
                    )



        

        # Compute intended target square for this move (for our trapdoor detection)
        dir_enum, _ = move
        dx, dy = 0, 0
        if dir_enum == enums.Direction.UP:
            dy = -1
        elif dir_enum == enums.Direction.DOWN:
            dy = 1
        elif dir_enum == enums.Direction.LEFT:
            dx = -1
        elif dir_enum == enums.Direction.RIGHT:
            dx = 1

        tx = cur_pos[0] + dx
        ty = cur_pos[1] + dy
        self.last_target = (tx, ty)

        # Update opponent last position for next turn's teleport detection
        self.opp_last_pos = cur_opp_pos

        return move
