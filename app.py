"""
Checkers Game - Flask Backend
AI: Minimax + Alpha-Beta Pruning
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import copy
import math
import random

app = Flask(__name__, static_folder=".")
CORS(app)

EMPTY   = 0
RED     = 1
BLACK   = 2
RED_K   = 3
BLACK_K = 4

DIFFICULTY_DEPTH = {"easy": 2, "medium": 4, "hard": 6}

def init_board():
    board = [[EMPTY]*8 for _ in range(8)]
    for r in range(3):
        for c in range(8):
            if (r + c) % 2 == 1:
                board[r][c] = BLACK
    for r in range(5, 8):
        for c in range(8):
            if (r + c) % 2 == 1:
                board[r][c] = RED
    return board

def owner(piece):
    if piece in (RED, RED_K):     return RED
    if piece in (BLACK, BLACK_K): return BLACK
    return EMPTY

def is_king(piece):
    return piece in (RED_K, BLACK_K)

def promote(board):
    for c in range(8):
        if board[0][c] == RED:   board[0][c] = RED_K
        if board[7][c] == BLACK: board[7][c] = BLACK_K

def get_directions(piece):
    dirs = []
    # Regular pieces: forward only
    if piece == RED:              dirs += [(-1,-1),(-1,1)]
    if piece == BLACK:            dirs += [( 1,-1),( 1,1)]
    # Kings: all diagonal directions (forward + backward)
    if piece == RED_K:            dirs += [(-1,-1),(-1,1),(1,-1),(1,1)]
    if piece == BLACK_K:          dirs += [( 1,-1),( 1,1),(-1,-1),(-1,1)]
    return dirs

def get_simple_moves(board, r, c):
    moves = []
    piece = board[r][c]
    for dr, dc in get_directions(piece):
        nr, nc = r+dr, c+dc
        if 0<=nr<8 and 0<=nc<8 and board[nr][nc]==EMPTY:
            new_b = copy.deepcopy(board)
            new_b[nr][nc] = new_b[r][c]
            new_b[r][c]   = EMPTY
            promote(new_b)
            moves.append({"from":[r,c],"to":[nr,nc],"board":new_b,"captures":[]})
    return moves

def get_captures(board, r, c, player, path=None, captured=None):
    if path     is None: path     = [[r,c]]
    if captured is None: captured = []
    piece   = board[r][c]
    results = []
    found   = False
    for dr, dc in get_directions(piece):
        mr, mc = r+dr,    c+dc
        lr, lc = r+2*dr, c+2*dc
        if not (0<=lr<8 and 0<=lc<8): continue
        if board[mr][mc]==EMPTY: continue
        if owner(board[mr][mc])==player: continue
        if [mr,mc] in captured: continue
        if board[lr][lc]!=EMPTY: continue
        found = True
        new_b = copy.deepcopy(board)
        new_b[lr][lc] = new_b[r][c]
        new_b[r][c]   = EMPTY
        new_b[mr][mc] = EMPTY
        promote(new_b)
        sub = get_captures(new_b, lr, lc, player, path+[[lr,lc]], captured+[[mr,mc]])
        if sub:
            results.extend(sub)
        else:
            results.append({"from":path[0],"to":[lr,lc],"board":new_b,"captures":captured+[[mr,mc]]})
    if not found and len(path)>1:
        results.append({"from":path[0],"to":[r,c],"board":board,"captures":captured})
    return results

def get_all_moves(board, player):
    captures = []
    normals  = []
    for r in range(8):
        for c in range(8):
            if owner(board[r][c])==player:
                caps = get_captures(board, r, c, player)
                captures.extend(caps)
                if not caps:
                    normals.extend(get_simple_moves(board, r, c))
    return captures if captures else normals

def get_moves_for_piece(board, r, c, player):
    # Get all possible moves for this piece: captures + normal moves
    # User can choose to capture OR move to a different square
    caps = get_captures(board, r, c, player)
    normals = get_simple_moves(board, r, c)
    return caps + normals  # Return both - user has full choice

def evaluate(board):
    score = 0
    for r in range(8):
        for c in range(8):
            p = board[r][c]
            if p==EMPTY: continue
            center = 0.2 if (2<=r<=5 and 2<=c<=5) else 0
            if p==BLACK:   score += 1 + r*0.05 + center
            elif p==BLACK_K: score += 1.5 + center
            elif p==RED:   score -= 1 + (7-r)*0.05 + center
            elif p==RED_K: score -= 1.5 + center
    return score

nodes_evaluated = 0

def minimax(board, depth, alpha, beta, maximizing):
    global nodes_evaluated
    nodes_evaluated += 1
    moves_b = get_all_moves(board, BLACK)
    moves_r = get_all_moves(board, RED)
    if not moves_b: return -1000+depth, None
    if not moves_r: return  1000-depth, None
    if depth==0:    return evaluate(board), None
    best_move = None
    if maximizing:
        best = -math.inf
        for m in moves_b:
            val,_ = minimax(m["board"], depth-1, alpha, beta, False)
            if val>best: best=val; best_move=m
            alpha = max(alpha, val)
            if beta<=alpha: break
        return best, best_move
    else:
        best = math.inf
        for m in moves_r:
            val,_ = minimax(m["board"], depth-1, alpha, beta, True)
            if val<best: best=val; best_move=m
            beta = min(beta, val)
            if beta<=alpha: break
        return best, best_move

@app.route("/new_game", methods=["POST"])
def new_game():
    return jsonify({"board": init_board(), "turn":"red", "status":"playing"})

@app.route("/get_moves", methods=["POST"])
def get_moves_route():
    data  = request.json
    board = data["board"]
    r, c  = data["row"], data["col"]
    if owner(board[r][c])!=RED:
        return jsonify({"moves":[]})
    moves = get_moves_for_piece(board, r, c, RED)
    return jsonify({"moves":[{"to":m["to"],"board":m["board"],"captures":m["captures"]} for m in moves]})

@app.route("/ai_suggest", methods=["POST"])
def ai_suggest():
    data       = request.json
    board      = data["board"]
    difficulty = data.get("difficulty","medium")
    depth      = DIFFICULTY_DEPTH.get(difficulty, 4)
    moves      = get_all_moves(board, RED)
    if not moves:
        return jsonify({"suggestion":None})

    best_move = None
    best_score = math.inf
    for m in moves:
        val,_ = minimax(m["board"], depth, -math.inf, math.inf, True)
        if val < best_score:
            best_score = val
            best_move = m

    if best_move:
        return jsonify({
            "suggestion": {
                "from": best_move["from"],
                "to": best_move["to"],
                "captures": best_move["captures"]
            }
        })
    return jsonify({"suggestion":None})

@app.route("/", methods=["GET"])
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/ai_move", methods=["POST"])
def ai_move():
    global nodes_evaluated
    nodes_evaluated = 0
    data       = request.json
    board      = data["board"]
    difficulty = data.get("difficulty","medium")
    depth      = DIFFICULTY_DEPTH.get(difficulty,4)

    # For hard, increase depth slightly
    if difficulty == "hard":
        depth = 8

    val, best  = minimax(board, depth, -math.inf, math.inf, True)
    if not best:
        return jsonify({"status":"red_wins","board":board,"nodes":nodes_evaluated})

    # For easy, sometimes pick a random move instead of best
    if difficulty == "easy" and random.random() < 0.4:  # 40% chance
        moves = get_all_moves(board, BLACK)
        if moves:
            best = random.choice(moves)

    new_board = best["board"]
    red_moves = get_all_moves(new_board, RED)
    blk_moves = get_all_moves(new_board, BLACK)
    red_count = sum(1 for r in range(8) for c in range(8) if owner(new_board[r][c])==RED)
    blk_count = sum(1 for r in range(8) for c in range(8) if owner(new_board[r][c])==BLACK)
    status = "playing"
    if red_count==0 or not red_moves: status="black_wins"
    if blk_count==0 or not blk_moves: status="red_wins"
    return jsonify({"board":new_board,"move":{"from":best["from"],"to":best["to"],"captures":best["captures"]},"status":status,"nodes":nodes_evaluated,"score":round(val,2)})

@app.route("/check_status", methods=["POST"])
def check_status():
    board     = request.json["board"]
    red_moves = get_all_moves(board, RED)
    blk_moves = get_all_moves(board, BLACK)
    red_count = sum(1 for r in range(8) for c in range(8) if owner(board[r][c])==RED)
    blk_count = sum(1 for r in range(8) for c in range(8) if owner(board[r][c])==BLACK)
    status = "playing"
    if red_count==0 or not red_moves: status="black_wins"
    if blk_count==0 or not blk_moves: status="red_wins"
    return jsonify({"status":status,"red_count":red_count,"blk_count":blk_count})

if __name__=="__main__":
    app.run(debug=True, port=5000)