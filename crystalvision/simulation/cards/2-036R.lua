-- Shalua: The [Card Name (Shelke)] you control gains +2000 power.
-- 《Dull》, put Shalua into the Break Zone: The next damage dealt to
-- [Card Name (Shelke)] becomes 0 this turn (every Shelke on the field as it
-- resolves: the printed clause names no controller).
return {
    power_grants = { { amount = 2000, card_name = "Shelke" } },
    activated = {
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            for _, shelke in ipairs(ctx:all_matching({ kind = "Forward", name = "Shelke" })) do
                shelke:prevent_next_damage()
            end
        end,
    },
}
