-- Rinoa (6-041L): When Rinoa enters the field, choose 1 Forward other than
-- Rinoa you control. Remove it from the game. Then, play the removed Forward
-- onto the field dull.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine", exclude_self = true })
        if not target then return end
        local card = target:card()
        target:remove_from_game()
        ctx:play_card(card, true)
    end,
}
