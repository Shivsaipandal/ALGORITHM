"""
Connect Four
============

Connect Four is a two player game played on a vertical grid of six rows and seven
columns.  Players take turns dropping a piece into a column and the piece falls to the
lowest empty cell of that column.  The first player to line up four of their own pieces
horizontally, vertically or diagonally wins.

Reference: https://en.wikipedia.org/wiki/Connect_Four

Besides the rules of the game, this module implements an opponent that chooses its
move with the minimax algorithm and alpha-beta pruning:

* https://en.wikipedia.org/wiki/Minimax
* https://en.wikipedia.org/wiki/Alpha%E2%80%93beta_pruning

Run ``python3 other/connect_four.py`` to play a game against that opponent.
"""

from __future__ import annotations

EMPTY = "."
FIRST_PLAYER = "X"
SECOND_PLAYER = "O"
ROW_COUNT = 6
COLUMN_COUNT = 7
CONNECT = 4
WIN_SCORE = 1_000_000

# A board is a list of rows, top row first, so board[-1] is the row pieces fall onto.
Board = list[list[str]]

# Steps used to walk a line of four cells: east, south, south-east and south-west.
LINE_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def create_board(rows: int = ROW_COUNT, columns: int = COLUMN_COUNT) -> Board:
    """
    Return an empty board of the requested size.

    >>> create_board(2, 3)
    [['.', '.', '.'], ['.', '.', '.']]
    >>> create_board(0, 3)
    Traceback (most recent call last):
        ...
    ValueError: A board needs at least one row and one column, got 0 x 3
    """
    if rows < 1 or columns < 1:
        msg = f"A board needs at least one row and one column, got {rows} x {columns}"
        raise ValueError(msg)
    return [[EMPTY] * columns for _ in range(rows)]


def board_to_string(board: Board) -> str:
    """
    Return a printable picture of the board with the column numbers underneath.

    >>> print(board_to_string(drop_piece(create_board(2, 3), 1, FIRST_PLAYER)))
    . . .
    . X .
    0 1 2
    """
    rows = [" ".join(row) for row in board]
    rows.append(" ".join(str(column) for column in range(len(board[0]))))
    return "\n".join(rows)


def other_piece(piece: str) -> str:
    """
    Return the piece of the opponent of the player owning ``piece``.

    >>> other_piece(FIRST_PLAYER)
    'O'
    >>> other_piece(SECOND_PLAYER)
    'X'
    >>> other_piece(EMPTY)
    Traceback (most recent call last):
        ...
    ValueError: '.' is not a player piece, expected 'X' or 'O'
    """
    if piece == FIRST_PLAYER:
        return SECOND_PLAYER
    if piece == SECOND_PLAYER:
        return FIRST_PLAYER
    msg = (
        f"{piece!r} is not a player piece, "
        f"expected {FIRST_PLAYER!r} or {SECOND_PLAYER!r}"
    )
    raise ValueError(msg)


def next_open_row(board: Board, column: int) -> int:
    """
    Return the row a piece dropped into ``column`` would land on.

    >>> board = create_board(3, 3)
    >>> next_open_row(board, 0)
    2
    >>> next_open_row(drop_piece(board, 0, FIRST_PLAYER), 0)
    1
    >>> next_open_row(board, 3)
    Traceback (most recent call last):
        ...
    ValueError: Column 3 is outside the board, pick a column between 0 and 2
    """
    if not 0 <= column < len(board[0]):
        msg = (
            f"Column {column} is outside the board, "
            f"pick a column between 0 and {len(board[0]) - 1}"
        )
        raise ValueError(msg)
    for row in reversed(range(len(board))):
        if board[row][column] == EMPTY:
            return row
    msg = f"Column {column} is already full"
    raise ValueError(msg)


def valid_columns(board: Board) -> list[int]:
    """
    Return the columns that still have room for a piece.

    >>> board = create_board(1, 3)
    >>> valid_columns(board)
    [0, 1, 2]
    >>> valid_columns(drop_piece(board, 1, FIRST_PLAYER))
    [0, 2]
    """
    return [column for column, cell in enumerate(board[0]) if cell == EMPTY]


def drop_piece(board: Board, column: int, piece: str) -> Board:
    """
    Return a new board with ``piece`` dropped into ``column``; ``board`` is untouched.

    >>> board = create_board(2, 2)
    >>> drop_piece(board, 0, FIRST_PLAYER)
    [['.', '.'], ['X', '.']]
    >>> board
    [['.', '.'], ['.', '.']]
    >>> drop_piece(board, 0, EMPTY)
    Traceback (most recent call last):
        ...
    ValueError: '.' is not a player piece, expected 'X' or 'O'
    """
    other_piece(piece)  # rejects anything that is not a player piece
    row = next_open_row(board, column)
    new_board = [list(board_row) for board_row in board]
    new_board[row][column] = piece
    return new_board


def winning_move(board: Board, piece: str) -> bool:
    """
    Return whether ``piece`` occupies four cells in a row, column or diagonal.

    >>> board = create_board(4, 4)
    >>> for column in (0, 1, 2):
    ...     board = drop_piece(board, column, FIRST_PLAYER)
    >>> winning_move(board, FIRST_PLAYER)
    False
    >>> winning_move(drop_piece(board, 3, FIRST_PLAYER), FIRST_PLAYER)
    True
    >>> winning_move(drop_piece(board, 3, SECOND_PLAYER), FIRST_PLAYER)
    False
    """
    rows, columns = len(board), len(board[0])
    for row in range(rows):
        for column in range(columns):
            if board[row][column] != piece:
                continue
            for row_step, column_step in LINE_DIRECTIONS:
                last_row = row + row_step * (CONNECT - 1)
                last_column = column + column_step * (CONNECT - 1)
                if not (0 <= last_row < rows and 0 <= last_column < columns):
                    continue
                if all(
                    board[row + row_step * step][column + column_step * step] == piece
                    for step in range(1, CONNECT)
                ):
                    return True
    return False


def is_draw(board: Board) -> bool:
    """
    Return whether the board is full, which ends the game when nobody has won.

    >>> is_draw(create_board(1, 2))
    False
    >>> is_draw(drop_piece(drop_piece(create_board(1, 2), 0, "X"), 1, "O"))
    True
    """
    return not valid_columns(board)


def _lines(board: Board) -> list[list[str]]:
    """
    Return every straight line of ``CONNECT`` cells that fits on the board.

    >>> _lines(create_board(1, 5))
    [['.', '.', '.', '.'], ['.', '.', '.', '.']]
    """
    rows, columns = len(board), len(board[0])
    lines = []
    for row in range(rows):
        for column in range(columns):
            for row_step, column_step in LINE_DIRECTIONS:
                last_row = row + row_step * (CONNECT - 1)
                last_column = column + column_step * (CONNECT - 1)
                if 0 <= last_row < rows and 0 <= last_column < columns:
                    lines.append(
                        [
                            board[row + row_step * step][column + column_step * step]
                            for step in range(CONNECT)
                        ]
                    )
    return lines


def score_line(line: list[str], piece: str) -> int:
    """
    Rate a single line of four cells from the point of view of ``piece``.

    Lines that are close to completion are worth more, and a line where the opponent
    only needs one more piece is a threat that has to be answered.

    >>> score_line(["X", "X", "X", "."], FIRST_PLAYER)
    5
    >>> score_line(["X", "X", ".", "."], FIRST_PLAYER)
    2
    >>> score_line(["O", "O", "O", "."], FIRST_PLAYER)
    -4
    >>> score_line(["X", "O", ".", "."], FIRST_PLAYER)
    0
    """
    own = line.count(piece)
    empty = line.count(EMPTY)
    opponent = len(line) - own - empty
    if own and opponent:  # the line is blocked, neither player can complete it
        return 0
    if own == CONNECT:
        return 100
    if own == CONNECT - 1:
        return 5
    if own == CONNECT - 2:
        return 2
    if opponent == CONNECT - 1:
        return -4
    return 0


def score_position(board: Board, piece: str) -> int:
    """
    Rate a whole board from the point of view of ``piece``.

    Central columns are worth a little extra because they take part in more lines.

    >>> score_position(create_board(), FIRST_PLAYER)
    0
    >>> score_position(create_board(), SECOND_PLAYER)
    0
    >>> board = drop_piece(create_board(), 3, FIRST_PLAYER)
    >>> score_position(board, FIRST_PLAYER) > score_position(board, SECOND_PLAYER)
    True
    """
    center = len(board[0]) // 2
    score = 3 * sum(row[center] == piece for row in board)
    return score + sum(score_line(line, piece) for line in _lines(board))


def minimax(
    board: Board,
    depth: int,
    alpha: int,
    beta: int,
    maximizing: bool,
    piece: str,
) -> tuple[int | None, int]:
    """
    Search the game tree and return the best ``(column, score)`` pair for ``piece``.

    ``maximizing`` says whether it is the turn of ``piece``, ``depth`` limits how many
    moves ahead the search looks, and ``alpha``/``beta`` prune branches that cannot
    influence the outcome.  ``None`` is returned as the column of a finished game.

    A win is worth more when it is closer, so the engine plays a winning move at once
    instead of postponing it.

    >>> board = create_board()
    >>> for column in (0, 1, 2):
    ...     board = drop_piece(board, column, FIRST_PLAYER)
    >>> column, score = minimax(board, 2, -WIN_SCORE, WIN_SCORE, True, FIRST_PLAYER)
    >>> column, score > 0
    (3, True)
    """
    opponent = other_piece(piece)
    if winning_move(board, piece):
        return None, WIN_SCORE + depth
    if winning_move(board, opponent):
        return None, -WIN_SCORE - depth
    columns = valid_columns(board)
    if not columns:
        return None, 0
    if depth == 0:
        return None, score_position(board, piece)

    best_column = columns[0]
    best_score = -WIN_SCORE * 2 if maximizing else WIN_SCORE * 2
    for column in columns:
        child = drop_piece(board, column, piece if maximizing else opponent)
        _, score = minimax(child, depth - 1, alpha, beta, not maximizing, piece)
        if maximizing:
            if score > best_score:
                best_column, best_score = column, score
            alpha = max(alpha, best_score)
        else:
            if score < best_score:
                best_column, best_score = column, score
            beta = min(beta, best_score)
        if alpha >= beta:  # the other player would never allow this branch
            break
    return best_column, best_score


def best_move(board: Board, piece: str, depth: int = 4) -> int:
    """
    Return the column ``piece`` should play, looking ``depth`` moves ahead.

    >>> board = create_board()
    >>> for column in (0, 1, 2):
    ...     board = drop_piece(board, column, FIRST_PLAYER)

    The player to move completes its own line of four,

    >>> best_move(board, FIRST_PLAYER, depth=2)
    3

    and the opponent has to block that same cell.

    >>> best_move(board, SECOND_PLAYER, depth=2)
    3
    >>> best_move(board, FIRST_PLAYER, depth=0)
    Traceback (most recent call last):
        ...
    ValueError: The search depth must be at least 1, got 0
    """
    if depth < 1:
        msg = f"The search depth must be at least 1, got {depth}"
        raise ValueError(msg)
    if not valid_columns(board):
        msg = "The board is full, there is no move left to play"
        raise ValueError(msg)
    column, _ = minimax(board, depth, -WIN_SCORE * 2, WIN_SCORE * 2, True, piece)
    if column is None:
        msg = "The game is already over, there is no move left to play"
        raise ValueError(msg)
    return column


def play_game(depth: int = 4) -> None:  # pragma: no cover
    """
    Play a game on the terminal: the human is ``X`` and the computer is ``O``.
    """
    board = create_board()
    piece = FIRST_PLAYER
    while True:
        print(board_to_string(board))
        if piece == FIRST_PLAYER:
            try:
                column = int(input("Your column: ").strip())
                board = drop_piece(board, column, piece)
            except ValueError as error:
                print(f"{error}, try again.")
                continue
        else:
            column = best_move(board, piece, depth)
            print(f"The computer plays column {column}.")
            board = drop_piece(board, column, piece)
        if winning_move(board, piece):
            print(board_to_string(board))
            winner = "You win!" if piece == FIRST_PLAYER else "The computer wins!"
            print(winner)
            return
        if is_draw(board):
            print(board_to_string(board))
            print("It is a draw!")
            return
        piece = other_piece(piece)


if __name__ == "__main__":
    import doctest

    doctest.testmod()
    play_game()
