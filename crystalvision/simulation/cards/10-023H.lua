-- Unei (10-023H): When you cast a Summon, choose 1 Forward you control. Remove
-- it from the game. Then, play the removed Forward onto the field dull. This
-- effect will trigger only during your turn and only once per turn.
return {
    summon_cast_scope = "mine",
    on_summon_cast = function(ctx)
        if not ctx:is_my_turn() or not ctx:mark_once_per_turn("unei") then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        if not target then return end
        local card = target:card()
        target:remove_from_game()
        ctx:play_card(card, true)
    end,
}
