import numpy as np
from game.board import Board

BOARD_SIZE = 8

def encode_board(
    b: Board,
    trap_belief_white: np.ndarray,   # kept for interface compatibility, ignored
    trap_belief_black: np.ndarray,   # kept for interface compatibility, ignored
    my_start: tuple[int, int],
    opp_start: tuple[int, int],
) -> np.ndarray:
    """
    Encode the current board state from the CURRENT PLAYER's perspective
    into a (C, 8, 8) float32 tensor.

    NOTE: Trap beliefs are *not* encoded as input planes anymore.
    Trap logic lives only in agent/MCTS (Bayes + search), not in the NN.
    """

    C = 17  # we drop the 2 trap planes
    planes = np.zeros((C, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    me = b.chicken_player
    opp = b.chicken_enemy

    def put(pos, channel, value: float = 1.0):
        x, y = pos
        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
            planes[channel, y, x] = value

    # 0: my chicken
    put(me.get_location(), 0)

    # 1: opponent chicken
    put(opp.get_location(), 1)

    # 2: my eggs
    for (x, y) in b.eggs_player:
        put((x, y), 2)

    # 3: opponent eggs
    for (x, y) in b.eggs_enemy:
        put((x, y), 3)

    # 4: my turds
    for (x, y) in b.turds_player:
        put((x, y), 4)

    # 5: opponent turds
    for (x, y) in b.turds_enemy:
        put((x, y), 5)

    # 6: my starting square
    put(my_start, 6)

    # 7: opponent starting square
    put(opp_start, 7)

    # 8 & 9: color of squares
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            if (x + y) % 2 == 0:
                planes[8, y, x] = 1.0  # white
            else:
                planes[9, y, x] = 1.0  # black

    # 10: turns remaining (normalized)
    total_turns = getattr(b, "MAX_TURNS", 40)
    turns_played = getattr(b, "turn_count", 0)
    turns_remaining = max(0, total_turns - turns_played)
    planes[10, :, :] = turns_remaining / float(total_turns)

    # 11: my turds left (normalized)
    my_turds_left = b.chicken_player.get_turds_left()
    planes[11, :, :] = my_turds_left / 5.0

    # 12: opponent turds left
    opp_turds_left = b.chicken_enemy.get_turds_left()
    planes[12, :, :] = opp_turds_left / 5.0

    # 13: my egg count (normalized)
    my_eggs = len(b.eggs_player)
    planes[13, :, :] = my_eggs / 40.0

    # 14: opponent egg count (normalized)
    opp_eggs = len(b.eggs_enemy)
    planes[14, :, :] = opp_eggs / 40.0

    # 15: egg score diff (normalized)
    planes[15, :, :] = (my_eggs - opp_eggs) / 40.0

    # 16: (optional) visited-by-me or other exploration plane
    # If you're using a visited set in training, you can pass it here and fill planes[16].
    # For now, you can leave it zeros or wire visited info later.

    return planes
