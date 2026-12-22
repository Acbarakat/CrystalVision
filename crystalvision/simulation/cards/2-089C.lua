-- Monk (Backup): 《Earth》《Earth》《Dull》, put Monk into the Break Zone: Choose 1
-- Forward. It gains +3000 power and Brave until the end of the turn.
local FORWARD = { kind = "Forward" }
return {
    activated = {
        cp_cost = { "Earth", "Earth" },
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then
                target:gain_power(3000)
                target:grant_keyword("Brave")
            end
        end,
    },
}
