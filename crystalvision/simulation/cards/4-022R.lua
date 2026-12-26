-- Montblanc (4-022R): EX BURST When Montblanc enters the field, you may
-- search for 1 [Card Name (Marche)] and add it to your hand.
-- 《火》《ダル》: Choose 1 Forward. Deal it 2000 damage. You can only use this
-- ability if you control [Card Name (Marche)].
local FORWARD = { kind = "Forward" }
local function find_marche(ctx)
    if ctx:may() then ctx:search_card_name("Marche") end
end

return {
    on_enter = find_marche,
    on_ex_burst = find_marche,
    activated = {
        cp_cost = { "Fire" },
        dull_source = true,
        condition = function(ctx)
            return ctx:controls_card_name("Marche") and ctx:has_target(FORWARD)
        end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(2000) end
        end,
    },
}
