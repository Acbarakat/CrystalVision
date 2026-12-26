-- Firion (6-019L): If you control a [Job (Rebel)] Forward, the cost required
-- to cast Firion is reduced by 2.
-- If your opponent controls 3 or more Forwards, Firion gains +1000 power and
-- Haste.
-- Put 1 Backup into the Break Zone: Until the end of the turn, Firion gains
-- First Strike and Brave.
local CROWD = { scope = "opponent", kind = "Forward", min = 3 }
return {
    cost_reduction = {
        amount = 2,
        condition = { scope = "mine", kind = "Forward", job = "Rebel", min = 1 },
    },
    power_grants = { { amount = 1000, scale = "self", condition = CROWD } },
    conditional_keywords = { { keyword = "Haste", condition = CROWD } },
    activated = {
        sacrifice_backup = true,
        on_resolve = function(ctx)
            local firion = ctx:source()
            firion:grant_keyword("First Strike")
            firion:grant_keyword("Brave")
        end,
    },
}
