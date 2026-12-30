// Classic Line4 player used only to measure the network: alpha-beta search with
// iterative deepening, a transposition table and a hand-written evaluation.
//
// Usage: line4_opponent <depth>
// Reads one position per line from standard input: 72 cells, top row first, then
// the player to move, for example "........(72 cells) X". Prints the chosen column.

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int ROWS = 8;
constexpr int COLUMNS = 9;
constexpr int CELLS = ROWS * COLUMNS;
constexpr int WIN_LENGTH = 4;
constexpr double WIN_SCORE = 100000.0;
constexpr double INFINITE = std::numeric_limits<double>::infinity();
constexpr std::size_t TABLE_SIZE = std::size_t{1} << 22;

constexpr std::array<std::array<int, 2>, 4> DIRECTIONS{{{0, 1}, {1, 0}, {1, 1}, {1, -1}}};
constexpr std::array<double, COLUMNS> CENTER_WEIGHTS{1, 2, 3, 4, 5, 4, 3, 2, 1};

bool inside(int row, int column) {
    return row >= 0 && row < ROWS && column >= 0 && column < COLUMNS;
}

// Every group of four cells that could become a winning line.
std::vector<std::array<int, WIN_LENGTH>> buildLines() {
    std::vector<std::array<int, WIN_LENGTH>> lines;
    for (int row = 0; row < ROWS; ++row) {
        for (int column = 0; column < COLUMNS; ++column) {
            for (const auto& [rowStep, columnStep] : DIRECTIONS) {
                if (!inside(row + 3 * rowStep, column + 3 * columnStep)) {
                    continue;
                }
                std::array<int, WIN_LENGTH> line{};
                for (int i = 0; i < WIN_LENGTH; ++i) {
                    line[i] = (row + i * rowStep) * COLUMNS + column + i * columnStep;
                }
                lines.push_back(line);
            }
        }
    }
    return lines;
}

// Players are 0 and 1. Row 0 is the bottom row. A cell holds player + 1, or 0 if empty.
class Board {
public:
    Board() {
        std::mt19937_64 random(2026);
        for (auto& key : keys_) {
            key = random();
        }
    }

    // Returns false when the text is not a valid position.
    bool load(const std::string& cells) {
        cells_.fill(0);
        heights_.fill(0);
        hash_ = 0;
        discs_ = 0;
        if (cells.size() != CELLS) {
            return false;
        }
        for (int row = 0; row < ROWS; ++row) {
            for (int column = 0; column < COLUMNS; ++column) {
                const char cell = cells[(ROWS - 1 - row) * COLUMNS + column];
                if (cell == '.') {
                    continue;
                }
                if ((cell != 'X' && cell != 'O') || heights_[column] != row) {
                    return false;
                }
                play(column, cell == 'X' ? 0 : 1);
            }
        }
        return true;
    }

    bool isPlayable(int column) const { return heights_[column] < ROWS; }
    bool isFull() const { return discs_ == CELLS; }
    std::uint64_t key(int player) const { return hash_ ^ keys_[2 * CELLS + player]; }

    void play(int column, int player) {
        const int cell = heights_[column]++ * COLUMNS + column;
        cells_[cell] = static_cast<std::uint8_t>(player + 1);
        hash_ ^= keys_[2 * cell + player];
        ++discs_;
    }

    void undo(int column, int player) {
        const int cell = --heights_[column] * COLUMNS + column;
        cells_[cell] = 0;
        hash_ ^= keys_[2 * cell + player];
        --discs_;
    }

    // Would a disc in this column complete a line?
    bool wins(int column, int player) const {
        const int row = heights_[column];
        for (const auto& [rowStep, columnStep] : DIRECTIONS) {
            const int length = 1 + count(row, column, rowStep, columnStep, player)
                + count(row, column, -rowStep, -columnStep, player);
            if (length >= WIN_LENGTH) {
                return true;
            }
        }
        return false;
    }

    // Open lines are worth more the closer they are to completion.
    double evaluate(int player) const {
        static const auto lines = buildLines();
        constexpr std::array<double, WIN_LENGTH + 1> OWN{0.0, 1.5, 7.0, 20.0, 0.0};
        constexpr std::array<double, WIN_LENGTH + 1> OTHER{0.0, 1.5, 8.0, 24.0, 0.0};
        double score = 0.0;
        for (const auto& line : lines) {
            std::array<int, 3> discs{};
            for (const int cell : line) {
                ++discs[cells_[cell]];
            }
            const int own = discs[player + 1];
            const int other = discs[2 - player];
            if (other == 0) {
                score += OWN[own];
            } else if (own == 0) {
                score -= OTHER[other];
            }
        }
        for (int cell = 0; cell < CELLS; ++cell) {
            if (cells_[cell] != 0) {
                const double weight = CENTER_WEIGHTS[cell % COLUMNS];
                score += cells_[cell] == player + 1 ? 1.8 * weight : -1.4 * weight;
            }
        }
        return score;
    }

private:
    int count(int row, int column, int rowStep, int columnStep, int player) const {
        int length = 0;
        row += rowStep;
        column += columnStep;
        while (inside(row, column) && cells_[row * COLUMNS + column] == player + 1) {
            ++length;
            row += rowStep;
            column += columnStep;
        }
        return length;
    }

    std::array<std::uint8_t, CELLS> cells_{};
    std::array<int, COLUMNS> heights_{};
    std::array<std::uint64_t, 2 * CELLS + 2> keys_{};
    std::uint64_t hash_ = 0;
    int discs_ = 0;
};

class AlphaBeta {
public:
    explicit AlphaBeta(int maxDepth) : maxDepth_(maxDepth), table_(TABLE_SIZE) {}

    int chooseMove(Board& board, int player) {
        for (const int column : CENTER_FIRST) {
            if (board.isPlayable(column) && board.wins(column, player)) {
                return column;
            }
        }
        // The scores of a shallow search give a good move order for the deeper one.
        std::array<double, COLUMNS> scores{};
        int best = -1;
        for (int depth = 1; depth <= maxDepth_; ++depth) {
            best = searchRoot(board, player, depth, scores);
        }
        return best;
    }

private:
    enum class Bound : std::uint8_t { Exact, Lower, Upper };

    struct Entry {
        std::uint64_t key = 0;
        double score = 0.0;
        int depth = -1;
        int move = -1;
        Bound bound = Bound::Exact;
    };

    static constexpr std::array<int, COLUMNS> CENTER_FIRST{4, 3, 5, 2, 6, 1, 7, 0, 8};

    int searchRoot(Board& board, int player, int depth, std::array<double, COLUMNS>& scores) {
        const std::vector<int> moves = orderMoves(board, player, -1, &scores);
        double alpha = -INFINITE;
        int best = -1;
        for (const int move : moves) {
            const double score = scoreMove(board, player, move, depth, alpha, INFINITE);
            scores[move] = score;
            if (best < 0 || score > alpha) {
                best = move;
            }
            alpha = std::max(alpha, score);
        }
        return best;
    }

    // Best score the player to move can reach, from that player's point of view.
    double negamax(Board& board, int player, int depth, double alpha, double beta) {
        if (board.isFull()) {
            return 0.0;
        }
        if (depth == 0) {
            return board.evaluate(player);
        }

        Entry& entry = table_[board.key(player) & (TABLE_SIZE - 1)];
        int tableMove = -1;
        if (entry.key == board.key(player) && entry.depth >= depth) {
            tableMove = entry.move;
            if (entry.bound == Bound::Exact) {
                return entry.score;
            }
            if (entry.bound == Bound::Lower) {
                alpha = std::max(alpha, entry.score);
            } else {
                beta = std::min(beta, entry.score);
            }
            if (alpha >= beta) {
                return entry.score;
            }
        }

        const double originalAlpha = alpha;
        double bestScore = -INFINITE;
        int bestMove = -1;
        for (const int move : orderMoves(board, player, tableMove, nullptr)) {
            const double score = scoreMove(board, player, move, depth, alpha, beta);
            if (score > bestScore) {
                bestScore = score;
                bestMove = move;
            }
            alpha = std::max(alpha, score);
            if (alpha >= beta) {
                history_[player][move] += depth * depth;
                break;
            }
        }

        if (entry.key != board.key(player) || entry.depth <= depth) {
            const Bound bound = bestScore <= originalAlpha ? Bound::Upper
                : bestScore >= beta                        ? Bound::Lower
                                                           : Bound::Exact;
            entry = Entry{board.key(player), bestScore, depth, bestMove, bound};
        }
        return bestScore;
    }

    double scoreMove(Board& board, int player, int move, int depth, double alpha, double beta) {
        if (board.wins(move, player)) {
            return WIN_SCORE + depth; // Prefer the faster win.
        }
        board.play(move, player);
        const double score = -negamax(board, 1 - player, depth - 1, -beta, -alpha);
        board.undo(move, player);
        return score;
    }

    // Good moves first: alpha-beta skips more of the tree when it sees them early.
    std::vector<int> orderMoves(
        const Board& board, int player, int tableMove, const std::array<double, COLUMNS>* scores) const {
        std::vector<std::pair<double, int>> ordered;
        for (int move = 0; move < COLUMNS; ++move) {
            if (!board.isPlayable(move)) {
                continue;
            }
            double priority = 10.0 * history_[player][move] + CENTER_WEIGHTS[move];
            priority += move == tableMove ? 500000.0 : 0.0;
            priority += board.wins(move, player) ? 250000.0 : 0.0;
            priority += scores != nullptr ? 100.0 * (*scores)[move] : 0.0;
            ordered.emplace_back(-priority, move);
        }
        std::sort(ordered.begin(), ordered.end());
        std::vector<int> moves;
        for (const auto& item : ordered) {
            moves.push_back(item.second);
        }
        return moves;
    }

    int maxDepth_;
    std::vector<Entry> table_;
    std::array<std::array<int, COLUMNS>, 2> history_{};
};

} // namespace

int main(int argc, char* argv[]) {
    try {
        const int depth = argc == 2 ? std::stoi(argv[1]) : 0;
        if (depth < 1) {
            throw std::invalid_argument("usage: line4_opponent <depth>");
        }
        AlphaBeta engine(depth);
        Board board;
        std::string cells;
        std::string player;
        while (std::cin >> cells >> player) {
            if (!board.load(cells) || board.isFull() || (player != "X" && player != "O")) {
                throw std::invalid_argument("invalid position");
            }
            std::cout << engine.chooseMove(board, player == "X" ? 0 : 1) << std::endl;
        }
    } catch (const std::exception& error) {
        std::cerr << "line4_opponent: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
