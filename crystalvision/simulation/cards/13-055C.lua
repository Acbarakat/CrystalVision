-- Ingus (13-055C): 《ダル》: Choose 1 [Job (Standard Unit)] Forward or [Job
-- (Warrior of Light)] Forward you control. Until the end of the turn, it gains
-- +1000 power and Brave. You can only use this ability during your Main Phase.
local ALLY = { kind = "Forward", scope = "mine", job = { "Standard Unit", "Warrior of Light" } }
return {
    activated = {
        dull_source = true,
        turn_only = true,
        condition = function(ctx)
            local phase = ctx.game.state.phase -- a str enum: a string in Lua
            return (phase == "main_1" or phase == "main_2") and ctx:has_target(ALLY)
        end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(ALLY)
            if not target then return end
            target:gain_power(1000)
            target:grant_keyword("Brave")
        end,
    },
}
