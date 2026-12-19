"""What both players have done this round: a list of moves, each with when, where and how it ended.

Only what can be seen on screen: moves, never button presses. Kept the same way for training and live play, looked at
once a decision (four frames). Markers found with tools/contact_test.py, the same for every character tried.
"""
import math

import numpy as np

LENGTH = 80                     # moves kept for each player: a whole round 19 times in 20 (about 50 on average)
FEATURES = 9                    # there, own, time ago (slow and fast scale), distance, height, hit, blocked, shielded
PATTERNS = 1024
# Standing, walking and crouching, and the later parts of something already listed: normals (2 goes on as 24), jumps
# (35 to 37, then 38 to 40, falling 20 and 32, landing 21), dashes (43, 44), back-dashes (46, 47), getting up (590, 593).
QUIET = frozenset((0, 10, 11, 12, 13, 14, 15, 20, 21, 23, 24, 25, 26, 29, 32, 38, 39, 40, 44, 47, 593))
BLOCKING = frozenset((17, 18, 19))
HURT = range(600, 700)          # from being hit to lying down
DEFENSIVE = BLOCKING | {80, 81, 82}


class MoveList:
    def __init__(self):
        self.clear()

    def clear(self):
        self.now = 0
        self.entries = ([], [])     # (move, when, distance, height, outcome), oldest first
        self.last = [None, None]    # (kind of move, lives, shields)

    def copy(self):
        other = MoveList()
        other.now, other.last = self.now, self.last
        other.entries = tuple(list(rows) for rows in self.entries)
        return other

    def add(self, patterns, lives, shields, gap, heights):
        """One decision. patterns, lives, successful shields in a row, and heights of both players, and their distance."""
        for side in (0, 1):
            move = patterns[side]
            kind = "hurt" if move in HURT else move
            before = self.last[side][0] if self.last[side] else None
            if kind != before and move not in QUIET:
                self.entries[side].append((move, self.now, gap, heights[side], None))
                del self.entries[side][:-LENGTH]
        for side in (0, 1):
            if self.last[side]:
                kind, life, shield = self.last[side]
                if shields[side] > shield:
                    self.mark(1 - side, 8)
                elif patterns[side] in BLOCKING and kind != patterns[side]:
                    self.mark(1 - side, 7)
                elif (patterns[side] in HURT and kind != "hurt") or (lives[side] < life and patterns[side] not in BLOCKING):
                    self.mark(1 - side, 6)
        self.last = [("hurt" if patterns[s] in HURT else patterns[s], lives[s], shields[s]) for s in (0, 1)]
        self.now += 1

    def mark(self, attacker, outcome):
        """How the attacker's latest attack ended."""
        rows = self.entries[attacker]
        for at in range(len(rows) - 1, -1, -1):
            if rows[at][0] not in DEFENSIVE and rows[at][0] not in HURT:
                rows[at] = rows[at][:4] + (outcome,)        # a new entry: copies share the old one
                return

    def read(self, characters):
        """(features [2, 2 * LENGTH, FEATURES], moves [2, 2 * LENGTH]). For each player: own, then theirs, newest first."""
        features = np.zeros((2, 2 * LENGTH, FEATURES), np.float32)
        numbers = np.zeros((2, 2 * LENGTH), np.int64)
        for who in (0, 1):
            rows = self.entries[who][::-1]
            if not rows:
                continue
            block = np.zeros((len(rows), FEATURES), np.float32)
            for row, (move, when, gap, height, outcome) in zip(block, rows):
                ago = self.now - 1 - when
                row[:6] = 1, 0, math.log1p(ago) / 4, min(ago, 60) / 60, min(gap, 2), max(-2, min(height, 2))
                if outcome:
                    row[outcome] = 1
            ids = [characters[who] * PATTERNS + min(max(row[0], 0), PATTERNS - 1) for row in rows]
            for side in (0, 1):
                at = 0 if side == who else LENGTH
                features[side, at:at + len(rows)] = block
                features[side, at:at + len(rows), 1] = side == who
                numbers[side, at:at + len(rows)] = ids
        return features, numbers
