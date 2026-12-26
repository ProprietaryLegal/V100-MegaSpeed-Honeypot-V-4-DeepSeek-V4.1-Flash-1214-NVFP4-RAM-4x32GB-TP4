# SPDX-License-Identifier: Apache-2.0
"""The numbers of csrc/v41ram/mailbox.h that Python needs, once."""

LAYERS, EXPERTS, TOP, CARDS = 40, 384, 6, 4
HIDDEN, INTER = 5120, 576
PARTS, LEARNED = 18, 19  # blocks of 32 inner columns in a record; in place of a number of them: as many as the program says (share.h)
# Bytes of one card's quarter of one expert, in the store and in a place on the card, and where its parts begin: codes of gate over up, the words
# of their scales, codes of down, the words of its scales.
RECORD = 4_538_368
UP_CODES_AT, UP_SCALES_AT, DOWN_CODES_AT, DOWN_SCALES_AT = 0, 2_949_120, 3_022_848, 4_497_408
