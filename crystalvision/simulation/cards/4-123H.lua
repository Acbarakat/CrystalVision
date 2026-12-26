-- Gau (4-123H): For each Monster you control, Gau gains +1000 power.
-- When Gau enters the field, choose 1 Monster of cost 2 or less in your Break
-- Zone. Play it onto the field.
-- Rage 《S》《水》《ダル》: Choose 1 Forward. Break it. You can only use this
-- ability if you control 3 or more Monsters.
local FORWARD = { kind = "Forward" }

-- A Monster that also became a Forward is still a Monster.
local function monsters(ctx)
    local total = 0
    for _, mine in ipairs(ctx:all_matching({ kind = "Character", scope = "mine" })) do
        if mine:card().card_type == "Monster" then total = total + 1 end
    end
    return total
end

return {
    power_grants = {
        { amount = 1000, scale = "count", count = { kind = "Monster", scope = "mine" } },
    },
    on_enter = function(ctx) ctx:play_from_break_zone("Monster", 2) end,
    activated = {
        cp_cost = { "Water" },
        dull_source = true,
        special_discard = true,
        condition = function(ctx) return monsters(ctx) >= 3 and ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:destroy() end
        end,
    },
}
