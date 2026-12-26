-- Squall (PR-108, printed as Re-014H/PR-108): Haste
-- When Squall enters the field or attacks, choose 1 Forward. It gains +2000
-- power until the end of the turn.
-- Damage 3 -- When Squall attacks, choose 1 Forward. It gains "This Forward
-- cannot block." until the end of the turn.
local FORWARD = { kind = "Forward" }
local function boost(ctx)
    local target = ctx:choose_target(FORWARD)
    if target then target:gain_power(2000) end
end
return {
    keywords = { "Haste" },
    on_enter = boost,
    on_attack = boost,
    on_attack_2 = function(ctx)
        if ctx:controller_damage() < 3 then return end
        local target = ctx:choose_target(FORWARD)
        if target then target:grant_keyword("Cannot Block") end
    end,
}
