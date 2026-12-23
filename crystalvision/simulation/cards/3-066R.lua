-- Barbariccia (3-066R): When Barbariccia enters the field, choose 1 Forward
-- opponent controls. Until the end of the turn, its power becomes 1000.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:set_power(1000) end
    end,
}
