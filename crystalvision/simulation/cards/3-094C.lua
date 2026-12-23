-- Pellinore (3-094C): The [Card Name (Brandelis)] you control gains Brave.
-- 《土》《1》《ダル》: Deal 1000 damage to all Forwards.
return {
    static_grants = { { keyword = "Brave", card_name = "Brandelis" } },
    activated = {
        cp_cost = { "Earth", "any" },
        dull_source = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "all" })) do
                forward:deal_damage(1000)
            end
        end,
    },
}
