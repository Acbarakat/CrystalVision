-- Zidane: Zidane cannot be chosen by your opponent's Summons or abilities.
-- (The printed "cannot be blocked by a Forward of cost 4 or more" clause is
-- read from card text by Game._is_block_legal.)
return {
    unselectable_by = {
        { kind = "any", opponent = true },
    },
}
