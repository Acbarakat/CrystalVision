-- Luneth (13-015C): 《1》《ダル》: Choose 1 [Job (Standard Unit)] Forward or [Job
-- (Warrior of Light)] Forward you control. Until the end of the turn, it gains
-- +1000 power and Haste. You can only use this ability during your turn.
local ALLY = { kind = "Forward", scope = "mine", job = { "Standard Unit", "Warrior of Light" } }
return {
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        turn_only = true,
        condition = function(ctx) return ctx:has_target(ALLY) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ALLY)
            if not target then return end
            target:gain_power(1000)
            target:grant_keyword("Haste")
        end,
    },
}
