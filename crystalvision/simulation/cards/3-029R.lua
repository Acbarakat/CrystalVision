-- Edward (3-029R): 《氷》《1》《ダル》: Your opponent discards 1 card from
-- his/her hand. You can only use this ability during your turn.
-- Escape 《S》: Edward cannot be chosen by your opponent's Summons or
-- abilities this turn.
return {
    activated = {
        cp_cost = { "Ice", "any" },
        dull_source = true,
        turn_only = true,
        on_resolve = function(ctx)
            ctx:discard_from_hand("opponent", 1)
        end,
    },
    activated2 = {
        special_discard = true,
        on_resolve = function(ctx)
            ctx:source():grant_keyword("Cannot Be Chosen By Opponent")
        end,
    },
}
