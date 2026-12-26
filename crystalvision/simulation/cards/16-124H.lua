-- Lightning (16-124H): When Lightning enters the field, choose 1 Forward. If
-- the number of Forwards your opponent controls is greater than the number of
-- Forwards you control, remove it from the game.
-- Switch Schemata 《S》: Remove Lightning from the game. Play Lightning onto the
-- field at the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        local theirs = ctx:count({ kind = "Forward", scope = "opponent" })
        if theirs > ctx:count({ kind = "Forward", scope = "mine" }) then
            target:remove_from_game()
        end
    end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx)
            local lightning = ctx:source()
            if not lightning or not lightning:is_on_field() then return end
            local card = lightning:card()
            lightning:remove_from_game()
            ctx:at_end_of_turn(function(later) later:play_card(card) end)
        end,
    },
}
