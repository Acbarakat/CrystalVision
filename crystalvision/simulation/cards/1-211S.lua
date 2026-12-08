-- Rygdea: damage an active Forward; if it breaks this turn, dull an opposing Forward.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward_filtered("all", nil, "active")
        if target then
            target:deal_damage(3000)
            ctx:mark_delayed_break(target)
        end
    end,
    on_delayed_break = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then target:dull() end
    end,
}
