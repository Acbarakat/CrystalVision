-- Time Mage (3-043C): 《氷》《氷》《氷》《ダル》, put Time Mage into the Break
-- Zone: Choose 1 Forward you control. Remove it from the game. Then, play
-- the removed Forward onto the field dull. You can only use this ability
-- during your turn.
return {
    activated = {
        cp_cost = { "Ice", "Ice", "Ice" },
        dull_source = true,
        discard_source = true,
        turn_only = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
            if not target then return end
            local card = target:card()
            target:remove_from_game()
            if not target:is_on_field() then ctx:play_card(card, true) end
        end,
    },
}
