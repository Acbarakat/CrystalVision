-- Bard (4-028C): 《氷》《氷》《2》《ダル》, put Bard into the Break Zone: Your
-- opponent discards 2 cards from his/her hand. You can only use this ability
-- during your turn.
return {
    activated = {
        cp_cost = { "Ice", "Ice", "any", "any" },
        dull_source = true,
        discard_source = true,
        turn_only = true,
        on_resolve = function(ctx) ctx:discard_from_hand("opponent", 2) end,
    },
}
