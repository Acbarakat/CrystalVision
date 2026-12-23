-- Black Mage (Backup): When Black Mage enters the field, choose 1 Forward
-- opponent controls. It loses 4000 power until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:gain_power(-4000) end
    end,
}
