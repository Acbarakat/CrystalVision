-- Flan (4-043C): 《氷》《ダル》: Search for 1 [Card Name (Flan)] and add it to
-- your hand.
-- 《ダル》, put Flan into the Break Zone: Your opponent discards 1 card from
-- his/her hand. You can only use this ability during your turn.
return {
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        on_resolve = function(ctx) ctx:search_card_name("Flan") end,
    },
    activated2 = {
        dull_source = true,
        discard_source = true,
        turn_only = true,
        on_resolve = function(ctx) ctx:discard_from_hand("opponent", 1) end,
    },
}
