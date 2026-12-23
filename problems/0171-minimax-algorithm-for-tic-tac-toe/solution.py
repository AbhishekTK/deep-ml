import numpy as np

def is_winner(board, player):
    # Check rows, columns, and diagonals
    for i in range(3):
        if all(board[i, j] == player for j in range(3)):
            return True
        if all(board[j, i] == player for j in range(3)):
            return True
    if all(board[i, i] == player for i in range(3)):
        return True
    if all(board[i, 2-i] == player for i in range(3)):
        return True
    return False

def is_full(board):
    return not any(board[i, j] == '' for i in range(3) for j in range(3))

def get_available_moves(board):
    return [(i, j) for i in range(3) for j in range(3) if board[i, j] == '']

def minimax_tictactoe(board: np.ndarray, player: str) -> tuple:
    """
    Returns the optimal move (row, col) for the given player ('X' or 'O') on the current board using Minimax.
    Args:
        board: 3x3 NumPy array with entries 'X', 'O', or ''
        player: 'X' or 'O'
    Returns:
        Tuple (row, col) for the optimal move
    """
    # Your code here
    # pass
    opponent = 'O' if player=='X' else 'X'

    def minimax(current_board,depth,is_maximizing):
        if is_winner(current_board,player):
            return 10 - depth
        if is_winner(current_board,opponent):
            return depth -10
        if is_full(current_board):
            return 0

        if is_maximizing:
            best_score = -float('inf')
            for r,c in get_available_moves(current_board):
                current_board[r,c] = player
                score = minimax(current_board,depth+1,False)
                current_board[r,c] = ''
                best_score = max(best_score,score)
            return best_score
        else:
            best_score = float('inf')
            for r,c in get_available_moves(current_board):
                current_board[r,c] = opponent
                score = minimax(current_board,depth+1,True)
                current_board[r,c] = ''
                best_score = min(best_score,score)
            return best_score
    best_move = None
    best_val = -float('inf')
    board_copy = board.copy()

    for r,c in get_available_moves(board_copy):
        board_copy[r,c] = player
        move_val = minimax(board_copy,0,False)
        board_copy[r,c] = ''

        if move_val>best_val:
            best_val = move_val
            best_move = (r,c)
    return best_move







        








