-- Capricious Thief: Capricious Thief cannot be blocked by a Forward of cost 5
-- or more (printed text, read by the block rules). Capricious Thief cannot be
-- chosen by your opponent's Summons or abilities during your opponent's turn.
return {
    unselectable_by = { { kind = "any", opponent = true, during = "opponent_turn" } },
}
