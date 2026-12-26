-- Black Waltz 3 (4-102R): When Black Waltz 3 enters the field, choose 1
-- Forward. It loses 2000 power until the end of the turn.
-- When Black Waltz 3 is put from the field into the Break Zone, choose 1
-- Forward. It loses 2000 power until the end of the turn.
local function weaken(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target then target:gain_power(-2000) end
end

return {
    on_enter = weaken,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then weaken(ctx) end
    end,
}
