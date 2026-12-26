-- Raubahn (4-096H): When Raubahn enters the field, choose 1 Forward opponent
-- controls. Deal it and Raubahn 9000 damage.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not target then return end
        target:deal_damage(9000)
        local raubahn = ctx:source()
        if raubahn and raubahn:is_on_field() then raubahn:deal_damage(9000) end
    end,
}
