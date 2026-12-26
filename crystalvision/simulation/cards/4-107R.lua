-- Nashu (4-107R): The [Card Name (Hildibrand)] you control gains Haste.
-- 《ダル》: Choose 1 [Card Name (Hildibrand)] you control. It gains +2000 power
-- until the end of the turn.
local HILDIBRAND = { kind = "Character", scope = "mine", name = "Hildibrand" }
return {
    static_grants = { { keyword = "Haste", card_name = "Hildibrand" } },
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(HILDIBRAND) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(HILDIBRAND)
            if target then target:gain_power(2000) end
        end,
    },
}
