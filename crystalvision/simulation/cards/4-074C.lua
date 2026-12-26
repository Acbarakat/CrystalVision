-- Dark Knight (4-074C): When Dark Knight enters the field, choose 1 Forward
-- you control. It gains +1000 power for each point of damage you have received
-- until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "mine" })
        if target then target:gain_power(1000 * ctx:controller_damage()) end
    end,
}
