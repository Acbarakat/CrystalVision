-- Ramuh (4-116C, Summon): EX BURST Select 1 of the 2 following actions.
-- "Choose 1 Forward of cost 2 or less. Break it." "Choose 1 Monster of cost 2
-- or less. Break it."
local FORWARD = { kind = "Forward", max_cost = 2 }
local MONSTER = { kind = "Monster", max_cost = 2 }
return {
    on_play = function(ctx)
        local mode = ctx:select_mode(
            { "Break a Forward of cost 2 or less", "Break a Monster of cost 2 or less" },
            { ctx:has_target(FORWARD), ctx:has_target(MONSTER) })
        if mode == 0 then return end
        local target = ctx:choose_target(mode == 1 and FORWARD or MONSTER)
        if target then target:destroy() end
    end,
}
