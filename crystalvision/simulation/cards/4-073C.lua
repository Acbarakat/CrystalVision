-- Atomos (4-073C, Summon): EX BURST Select 1 of the 2 following actions.
-- "Choose 1 dull Forward. Break it." "Choose 1 Forward. Deal it 8000 damage."
local DULL = { kind = "Forward", dull = true }
local FORWARD = { kind = "Forward" }
return {
    on_play = function(ctx)
        local mode = ctx:select_mode(
            { "Break a dull Forward", "Deal a Forward 8000 damage" },
            { ctx:has_target(DULL), ctx:has_target(FORWARD) })
        if mode == 1 then
            local target = ctx:choose_target(DULL)
            if target then target:destroy() end
        elseif mode == 2 then
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(8000) end
        end
    end,
}
