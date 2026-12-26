-- Edgar (4-004H): EX BURST When Edgar enters the field, you may search for 1
-- [Card Name (Sabin)] and add it to your hand.
-- 《ダル》: Choose 1 Forward. Deal it 2000 damage.
-- Drill 《S》《火》《火》《1》《ダル》: Choose 1 Forward. Break it.
local function find_sabin(ctx)
    if ctx:may() then ctx:search_card_name("Sabin") end
end

return {
    on_enter = find_sabin,
    on_ex_burst = find_sabin,
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(2000) end
        end,
    },
    activated2 = {
        cp_cost = { "Fire", "Fire", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:destroy() end
        end,
    },
}
