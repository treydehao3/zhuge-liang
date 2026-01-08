from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch

from game import board as board_mod, enums
from .encode import encode_board

DIRECTIONS = [
    enums.Direction.UP,
    enums.Direction.DOWN,
    enums.Direction.LEFT,
    enums.Direction.RIGHT,
]

MOVE_TYPES = [
    enums.MoveType.PLAIN,
    enums.MoveType.EGG,
    enums.MoveType.TURD,
]

Move = Tuple[enums.Direction, enums.MoveType]

def move_to_index(move) -> int:
    d, mt = move
    di = DIRECTIONS.index(d)
    mi = MOVE_TYPES.index(mt)
    return mi * len(DIRECTIONS) + di  # 0..11

@dataclass
class MCTSNode:
    board: board_mod.Board
    my_start: Tuple[int, int]
    opp_start: Tuple[int, int]
    parent: Optional["MCTSNode"] = None

    children: Dict[Move, "MCTSNode"] = field(default_factory=dict)
    N: Dict[Move, int] = field(default_factory=dict)
    W: Dict[Move, float] = field(default_factory=dict)
    Q: Dict[Move, float] = field(default_factory=dict)
    P: Dict[Move, float] = field(default_factory=dict)

    is_expanded: bool = False

    def expand(self, priors: Dict[Move, float]):
        self.is_expanded = True
        self.P = priors
        for move, p in priors.items():
            if move not in self.children:
                self.children[move] = None
            self.N.setdefault(move, 0)
            self.W.setdefault(move, 0.0)
            self.Q.setdefault(move, 0.0)

    def is_leaf(self) -> bool:
        return not self.is_expanded


class MCTS:
    def __init__(self, net, device, c_puct: float = 1.5):
        self.net = net
        self.device = device
        self.c_puct = c_puct

    def _move_to_index(self, move: Move) -> int:
        d, m = move
        di = DIRECTIONS.index(d)
        mi = MOVE_TYPES.index(m)
        return mi * len(DIRECTIONS) + di  # 0..11

    def _get_legal_moves(self, b: board_mod.Board) -> List[Move]:
        return b.get_valid_moves()

    def _is_terminal(self, b: board_mod.Board) -> bool:
        if b is None:
            return True
        return len(b.get_valid_moves()) == 0

    def _evaluate_leaf(
        self,
        node: MCTSNode,
        trap_belief_white: np.ndarray,
        trap_belief_black: np.ndarray,
    ) -> float:
        b = node.board

        legal_moves = self._get_legal_moves(b)
        if not legal_moves:
            node.is_expanded = True
            return -1.0  # loss for player to move

        planes = encode_board(
            b,
            trap_belief_white,
            trap_belief_black,
            node.my_start,
            node.opp_start,
        )
        x = torch.from_numpy(planes).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.net(x)
            policy_logits = policy_logits[0]  # (12,)
            v = float(value[0].item())

        policy = torch.softmax(policy_logits, dim=-1).cpu().numpy()
        priors: Dict[Move, float] = {}
        total = 0.0
        for move in legal_moves:
            idx = self._move_to_index(move)
            p = float(policy[idx])
            priors[move] = p
            total += p

        if total > 0:
            for m in priors:
                priors[m] /= total
        else:
            unif = 1.0 / len(legal_moves)
            for m in priors:
                priors[m] = unif

        node.expand(priors)
        return v

    def _select_child(self, node: MCTSNode) -> Tuple[Move, MCTSNode]:
        total_N = sum(node.N.values()) + 1e-8

        best_score = -1e9
        best_move = None
        best_child = None

        for move in node.P.keys():
            N_sa = node.N.get(move, 0)
            Q_sa = node.Q.get(move, 0.0)
            P_sa = node.P.get(move, 0.0)

            U_sa = self.c_puct * P_sa * np.sqrt(total_N) / (1 + N_sa)
            score = Q_sa + U_sa

            if score > best_score:
                best_score = score
                best_move = move
                best_child = node.children[move]

        if best_child is None:
            dir_enum, move_type = best_move
            new_board = node.board.forecast_move(dir_enum, move_type)

            if new_board is None:
                # Treat this move as leading to a terminal child
                # (no further moves possible from here)
                best_child = MCTSNode(
                    board=None,
                    my_start=node.opp_start,   # arbitrary; won't be used for encoding
                    opp_start=node.my_start,
                    parent=node,
                )
            else:
                new_board = new_board.reverse_perspective()
                # swap starting squares for new perspective
                new_my_start = node.opp_start
                new_opp_start = node.my_start
                best_child = MCTSNode(
                    new_board,
                    my_start=new_my_start,
                    opp_start=new_opp_start,
                    parent=node,
                )

            node.children[best_move] = best_child

        return best_move, best_child

    def _simulate(
        self,
        root: MCTSNode,
        trap_belief_white: np.ndarray,
        trap_belief_black: np.ndarray,
    ):
        node = root
        path: List[Tuple[MCTSNode, Move]] = []

        while not node.is_leaf():
            move, next_node = self._select_child(node)
            path.append((node, move))
            node = next_node
            if self._is_terminal(node.board):
                break

        if self._is_terminal(node.board):
            v = -1.0
        else:
            v = self._evaluate_leaf(node, trap_belief_white, trap_belief_black)

        for parent, move in reversed(path):
            N = parent.N.get(move, 0) + 1
            W = parent.W.get(move, 0.0) + v
            parent.N[move] = N
            parent.W[move] = W
            parent.Q[move] = W / N
            v = -v

    def _net_value(
        self,
        board: board_mod.Board,
        trap_belief_white: np.ndarray,
        trap_belief_black: np.ndarray,
        my_start: Tuple[int, int],
        opp_start: Tuple[int, int],
    ) -> float:
        """
        Evaluate a board position using the neural net, from the CURRENT PLAYER's perspective.
        """
        planes = encode_board(
            board,
            trap_belief_white,
            trap_belief_black,
            my_start,
            opp_start,
        )
        x = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, value = self.net(x)
        return float(value[0].item())

    def evaluate_move_one_ply(
        self,
        root_board: board_mod.Board,
        move: Move,
        trap_belief_white: np.ndarray,
        trap_belief_black: np.ndarray,
        my_start: Tuple[int, int],
        opp_start: Tuple[int, int],
        time_left,
    ) -> float:
        """
        Simple 1-ply adversarial evaluation:
          - We play `move`
          - Opponent answers with their best move (worst for us)
          - Return the resulting value from OUR perspective.
        """
        dir_enum, move_type = move
        next_board = root_board.forecast_move(dir_enum, move_type)
        if next_board is None:
            # illegal / immediately losing
            return -1.0

        # After our move, it's opponent's turn; switch perspective.
        next_board = next_board.reverse_perspective()

        opp_moves = next_board.get_valid_moves()
        if not opp_moves:
            # Opponent has no moves -> great for us
            return 1.0

        worst_for_us = float("inf")

        for opp_move in opp_moves:
            if time_left() < 0.2:
                break

            odir, omtype = opp_move
            nb2 = next_board.forecast_move(odir, omtype)
            if nb2 is None:
                # Opponent makes a blunder -> good for us
                val_us = 1.0
            else:
                # After opp move, it's our turn again; swap back perspective.
                nb2 = nb2.reverse_perspective()
                val_us = self._net_value(
                    nb2,
                    trap_belief_white,
                    trap_belief_black,
                    my_start,
                    opp_start,
                )

            if val_us < worst_for_us:
                worst_for_us = val_us

        # If we ran out of time and never evaluated, treat as neutral
        if worst_for_us == float("inf"):
            worst_for_us = 0.0

        return worst_for_us
    
    def _root_policy_from_node(self, node: MCTSNode) -> np.ndarray:
        """
        Build a 12-dim policy vector from visit counts at the root.
        """
        pi = np.zeros(12, dtype=np.float32)
        total = sum(node.N.values())
        if total == 0:
            return pi

        for move, N_sa in node.N.items():
            idx = self._move_to_index(move)
            pi[idx] = N_sa / total

        return pi

    def select_move(
        self,
        root_board: board_mod.Board,
        trap_belief_white: np.ndarray,
        trap_belief_black: np.ndarray,
        my_start: Tuple[int, int],
        opp_start: Tuple[int, int],
        time_left,
        num_simulations: int = 200,
        return_pi: bool = False,
        add_noise: bool = False,
        noise_alpha: float = 0.3,
        noise_epsilon: float = 0.25,
    ):
        """
        If return_pi is False (default): return just the chosen Move.
        If return_pi is True: return (Move, pi) where pi is a 12-dim numpy array
        of MCTS visit-count probabilities at the root.
        """
        root = MCTSNode(root_board, my_start=my_start, opp_start=opp_start)
        self._evaluate_leaf(root, trap_belief_white, trap_belief_black)

        if add_noise:
            # Add Dirichlet noise to priors at the root to encourage exploration
            legal_moves = list(root.P.keys())
            if legal_moves:
                alpha_vec = [noise_alpha] * len(legal_moves)
                noise = np.random.dirichlet(alpha_vec).astype(np.float32)
                for (move, n) in zip(legal_moves, noise):
                    root.P[move] = (1 - noise_epsilon) * root.P[move] + noise_epsilon * n
        for _ in range(num_simulations):
            if time_left() < 0.1:
                break
            self._simulate(root, trap_belief_white, trap_belief_black)

        # If MCTS never expanded anything, fall back to any legal move
        legal_moves = self._get_legal_moves(root_board)
        if not root.N:
            if not legal_moves:
                move = (DIRECTIONS[0], MOVE_TYPES[0])
            else:
                move = legal_moves[0]
            pi = np.zeros(12, dtype=np.float32)
            if return_pi:
                return move, pi
            return move

        best_move = max(root.N.items(), key=lambda kv: kv[1])[0]
        pi = self._root_policy_from_node(root)

        if return_pi:
            return best_move, pi
        return best_move

