-- Black Belt (4-078C): When Black Belt enters the field, choose 1 Forward you
-- control. It gains +5000 power until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        if target then target:gain_power(5000) end
    end,
}
