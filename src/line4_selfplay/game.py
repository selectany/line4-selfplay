"""Rules of Line4: 9 columns, 8 rows, discs fall to the bottom, four in a row wins."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ROWS = 8
COLUMNS = 9
WIN_LENGTH = 4
FEATURES = 2 * ROWS * COLUMNS + COLUMNS

FIRST = 1
SECOND = -1
SYMBOLS = {FIRST: "X", SECOND: "O", 0: "."}

_DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


@dataclass(frozen=True, slots=True, eq=False)
class Position:
    """An immutable board. Row 0 is the top row; cells hold FIRST, SECOND or 0."""

    cells: np.ndarray = field(default_factory=lambda: np.zeros((ROWS, COLUMNS), dtype=np.int8))
    to_move: int = FIRST
    winner: int = 0

    @classmethod
    def from_rows(cls, rows: list[str], to_move: int) -> Position:
        """Build a position from text rows, top row first, using X, O and a dot."""
        values = {symbol: player for player, symbol in SYMBOLS.items()}
        cells = np.array([[values[symbol] for symbol in row] for row in rows], dtype=np.int8)
        if cells.shape != (ROWS, COLUMNS):
            raise ValueError(f"Expected {ROWS} rows of {COLUMNS} cells.")
        winners = (
            int(cells[row, column])
            for row, column in np.argwhere(cells)
            if _completes_line(cells, row, column, cells[row, column])
        )
        return cls(cells, to_move, next(winners, 0))

    def to_rows(self) -> list[str]:
        return ["".join(SYMBOLS[int(cell)] for cell in row) for row in self.cells]

    def legal_moves(self) -> list[int]:
        return np.flatnonzero(self.cells[0] == 0).tolist()

    @property
    def is_over(self) -> bool:
        return self.winner != 0 or bool(self.cells[0].all())

    def play(self, column: int) -> Position:
        row = self._landing_row(column)
        cells = self.cells.copy()
        cells[row, column] = self.to_move
        won = _completes_line(cells, row, column, self.to_move)
        return Position(cells, -self.to_move, self.to_move if won else 0)

    def winning_moves(self, player: int) -> list[int]:
        """Columns where a disc of this player would complete a line right now."""
        return [
            column
            for column in self.legal_moves()
            if _completes_line(self.cells, self._landing_row(column), column, player)
        ]

    def features(self) -> np.ndarray:
        """Network input: own discs, opponent discs, playable columns."""
        return np.concatenate(
            [
                (self.cells == self.to_move).ravel(),
                (self.cells == -self.to_move).ravel(),
                self.cells[0] == 0,
            ]
        ).astype(np.float32)

    def _landing_row(self, column: int) -> int:
        empty = ROWS - int(np.count_nonzero(self.cells[:, column]))
        if empty == 0:
            raise ValueError(f"Column {column} is full.")
        return empty - 1


def center_first(columns: list[int]) -> list[int]:
    """Order columns from the middle outwards; the left one first on a tie."""
    return sorted(columns, key=lambda column: (abs(column - COLUMNS // 2), column))


def _completes_line(cells: np.ndarray, row: int, column: int, player: int) -> bool:
    for row_step, column_step in _DIRECTIONS:
        length = 1
        for sign in (1, -1):
            r, c = row + sign * row_step, column + sign * column_step
            while 0 <= r < ROWS and 0 <= c < COLUMNS and cells[r, c] == player:
                length += 1
                r += sign * row_step
                c += sign * column_step
        if length >= WIN_LENGTH:
            return True
    return False
