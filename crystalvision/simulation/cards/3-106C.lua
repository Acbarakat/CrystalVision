-- Black Mage (3-106C): When Black Mage enters the field, choose 1 Forward
-- opponent controls. If you control 4 or more [Card Name (Black Mage)], it
-- loses 8000 power until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target and ctx:count({ scope = "mine", name = "Black Mage" }) >= 4 then
            target:gain_power(-8000)
        end
    end,
}
