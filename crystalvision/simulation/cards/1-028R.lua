-- Reynn: EX BURST When Reynn enters the field, you may search for 1
-- [Card Name (Lann)] and add it to your hand.
-- 《Fire》《1》《Dull》: Choose 1 [Card Name (Lann)]. It gains +1000 power
-- until the end of the turn.
local function search_lann(ctx)
    if ctx:may() then ctx:search_card_name("Lann") end
end

return {
    on_enter = search_lann,
    on_ex_burst = search_lann,
    activated = {
        cp_cost = { "Fire", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Character", name = "Lann" })
            if target then target:gain_power(1000) end
        end,
    },
}
