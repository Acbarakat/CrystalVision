-- Genesis (3-033L): When Genesis enters the field, choose 1 Forward opponent
-- controls. Dull it and Freeze it.
-- When Genesis deals damage to your opponent, your opponent discards 1 card
-- from his/her hand.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then
            target:dull()
            target:freeze()
        end
    end,
    on_damage_opponent = function(ctx)
        ctx:discard_from_hand("opponent", 1)
    end,
}
